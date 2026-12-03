/* RTX numerical regression for the official cuDNN NWH causal-conv ABI. */
#include <cudnn.h>
#include <cuda_runtime_api.h>

#define NVK_CUDNN_CAUSAL_NWH_ORACLE_NO_MAIN
#include "cudnn_causal_conv1d_nwh_cpu_oracle.c"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const float kNwhNoWriteSentinel = -91.625f;

static void nwh_fail(const char *operation, const char *detail) {
  fprintf(stderr, "causal convolution NWH RTX regression: %s: %s\n", operation,
          detail);
  exit(EXIT_FAILURE);
}

static void nwh_check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    nwh_fail(operation, cudaGetErrorString(status));
}

static void nwh_check_cudnn(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS)
    nwh_fail(operation, cudnnGetErrorString(status));
}

static void nwh_expect_cudnn(cudnnStatus_t actual, cudnnStatus_t expected,
                             const char *operation) {
  if (actual != expected) {
    fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n", operation,
            cudnnGetErrorString(actual), (int)actual,
            cudnnGetErrorString(expected), (int)expected);
    exit(EXIT_FAILURE);
  }
}

#define NWH_CUDA(call) nwh_check_cuda((call), #call)
#define NWH_CUDNN(call) nwh_check_cudnn((call), #call)

static float *nwh_alloc_device(size_t count) {
  float *pointer = NULL;
  NWH_CUDA(cudaMalloc((void **)&pointer, count * sizeof(float)));
  return pointer;
}

static void nwh_copy_to(float *device, const float *host, size_t count) {
  NWH_CUDA(cudaMemcpy(device, host, count * sizeof(float), cudaMemcpyHostToDevice));
}

static void nwh_copy_from(float *host, const float *device, size_t count) {
  NWH_CUDA(cudaMemcpy(host, device, count * sizeof(float), cudaMemcpyDeviceToHost));
}

static float nwh_compare(const char *name, const float *actual,
                         const float *expected, size_t count) {
  float max_abs_error = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float error = fabsf(actual[i] - expected[i]);
    if (!isfinite(actual[i]) ||
        error > 4.0e-5f * (1.0f + fabsf(expected[i]))) {
      fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g, abs error %.9g\n",
              name, i, actual[i], expected[i], error);
      exit(EXIT_FAILURE);
    }
    if (error > max_abs_error)
      max_abs_error = error;
  }
  return max_abs_error;
}

static void nwh_check_unchanged(const char *name, const float *actual,
                                size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (actual[i] != kNwhNoWriteSentinel) {
      fprintf(stderr, "%s[%zu] changed after rejected NWH call: %.9g\n", name,
              i, actual[i]);
      exit(EXIT_FAILURE);
    }
}

static void run_nwh_regression(void) {
  float x[ELEMENTS], weight[WEIGHTS], bias[DIM], dy[ELEMENTS];
  float y_identity[ELEMENTS], y_silu[ELEMENTS];
  float dx_identity[ELEMENTS], dx_silu[ELEMENTS];
  float dw_identity[WEIGHTS], dw_silu[WEIGHTS];
  float db_identity[DIM], db_silu[DIM];
  float init_dw_identity[WEIGHTS], init_dw_silu[WEIGHTS];
  float init_db_identity[DIM], init_db_silu[DIM];
  float actual_y_identity[ELEMENTS], actual_y_silu[ELEMENTS];
  float actual_y_second_stream[ELEMENTS];
  float actual_dx_identity[ELEMENTS], actual_dx_silu[ELEMENTS];
  float actual_dw_identity[WEIGHTS], actual_dw_silu[WEIGHTS];
  float actual_db_identity[DIM], actual_db_silu[DIM];

  causal_nwh_verify_cpu_oracle();
  causal_nwh_fill_inputs(x, weight, bias, dy);
  causal_nwh_forward(x, weight, bias, ACTIVATION_IDENTITY, y_identity);
  causal_nwh_forward(x, weight, bias, ACTIVATION_SILU, y_silu);
  for (int i = 0; i < WEIGHTS; ++i) {
    init_dw_identity[i] = 0.17f + i * 0.003f;
    init_dw_silu[i] = -0.11f + i * 0.002f;
    dw_identity[i] = init_dw_identity[i];
    dw_silu[i] = init_dw_silu[i];
  }
  for (int c = 0; c < DIM; ++c) {
    init_db_identity[c] = -0.21f + c * 0.04f;
    init_db_silu[c] = 0.09f - c * 0.025f;
    db_identity[c] = init_db_identity[c];
    db_silu[c] = init_db_silu[c];
  }
  causal_nwh_backward(x, weight, bias, dy, ACTIVATION_IDENTITY,
                      dx_identity, dw_identity, db_identity);
  causal_nwh_backward(x, weight, bias, dy, ACTIVATION_SILU,
                      dx_silu, dw_silu, db_silu);

  float *device_x = nwh_alloc_device(ELEMENTS);
  float *device_weight = nwh_alloc_device(WEIGHTS);
  float *device_bias = nwh_alloc_device(DIM);
  float *device_dy = nwh_alloc_device(ELEMENTS);
  float *device_y_identity = nwh_alloc_device(ELEMENTS);
  float *device_y_silu = nwh_alloc_device(ELEMENTS);
  float *device_y_second_stream = nwh_alloc_device(ELEMENTS);
  float *device_dx_identity = nwh_alloc_device(ELEMENTS);
  float *device_dx_silu = nwh_alloc_device(ELEMENTS);
  float *device_dw_identity = nwh_alloc_device(WEIGHTS);
  float *device_dw_silu = nwh_alloc_device(WEIGHTS);
  float *device_db_identity = nwh_alloc_device(DIM);
  float *device_db_silu = nwh_alloc_device(DIM);
  float *device_no_write_y = nwh_alloc_device(ELEMENTS);
  float *device_no_write_dx = nwh_alloc_device(ELEMENTS);
  float *device_no_write_dw = nwh_alloc_device(WEIGHTS);
  float *device_no_write_db = nwh_alloc_device(DIM);
  cudaStream_t stream0 = NULL, stream1 = NULL;
  NWH_CUDA(cudaStreamCreate(&stream0));
  NWH_CUDA(cudaStreamCreate(&stream1));
  nwh_copy_to(device_x, x, ELEMENTS);
  nwh_copy_to(device_weight, weight, WEIGHTS);
  nwh_copy_to(device_bias, bias, DIM);
  nwh_copy_to(device_dy, dy, ELEMENTS);
  nwh_copy_to(device_dw_identity, init_dw_identity, WEIGHTS);
  nwh_copy_to(device_dw_silu, init_dw_silu, WEIGHTS);
  nwh_copy_to(device_db_identity, init_db_identity, DIM);
  nwh_copy_to(device_db_silu, init_db_silu, DIM);

  NWH_CUDNN(cudnnSubquadraticOpsVersionCheck());
  NWH_CUDNN(cudnnCausalConv1dNwhForward(
      stream0, device_x, device_weight, device_bias, device_y_identity, BATCH,
      DIM, SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY));
  NWH_CUDNN(cudnnCausalConv1dNwhForward(
      stream1, device_x, device_weight, device_bias, device_y_silu, BATCH, DIM,
      SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_SILU));
  NWH_CUDNN(cudnnCausalConv1dNwhForward(
      stream1, device_x, device_weight, device_bias, device_y_second_stream,
      BATCH, DIM, SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY));
  NWH_CUDA(cudaStreamSynchronize(stream0));
  NWH_CUDA(cudaStreamSynchronize(stream1));
  nwh_copy_from(actual_y_identity, device_y_identity, ELEMENTS);
  nwh_copy_from(actual_y_silu, device_y_silu, ELEMENTS);
  nwh_copy_from(actual_y_second_stream, device_y_second_stream, ELEMENTS);

  const float max_y_identity =
      nwh_compare("NWH forward identity", actual_y_identity, y_identity,
                  ELEMENTS);
  const float max_y_silu =
      nwh_compare("NWH forward SiLU", actual_y_silu, y_silu, ELEMENTS);
  (void)nwh_compare("NWH second stream", actual_y_second_stream, y_identity,
                    ELEMENTS);

  NWH_CUDNN(cudnnCausalConv1dNwhBackward(
      stream0, device_x, device_weight, device_bias, device_dy,
      device_dx_identity, device_dw_identity, device_db_identity, BATCH, DIM,
      SEQ_LEN, KERNEL_SIZE, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY));
  NWH_CUDNN(cudnnCausalConv1dNwhBackward(
      stream1, device_x, device_weight, device_bias, device_dy, device_dx_silu,
      device_dw_silu, device_db_silu, BATCH, DIM, SEQ_LEN, KERNEL_SIZE,
      CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
      CUDNN_CAUSAL_CONV1D_ACTIVATION_SILU));
  NWH_CUDA(cudaStreamSynchronize(stream0));
  NWH_CUDA(cudaStreamSynchronize(stream1));
  nwh_copy_from(actual_dx_identity, device_dx_identity, ELEMENTS);
  nwh_copy_from(actual_dx_silu, device_dx_silu, ELEMENTS);
  nwh_copy_from(actual_dw_identity, device_dw_identity, WEIGHTS);
  nwh_copy_from(actual_dw_silu, device_dw_silu, WEIGHTS);
  nwh_copy_from(actual_db_identity, device_db_identity, DIM);
  nwh_copy_from(actual_db_silu, device_db_silu, DIM);

  const float max_dx_identity =
      nwh_compare("NWH backward dx identity", actual_dx_identity, dx_identity,
                  ELEMENTS);
  const float max_dx_silu =
      nwh_compare("NWH backward dx SiLU", actual_dx_silu, dx_silu, ELEMENTS);
  const float max_dw_identity =
      nwh_compare("NWH accumulated dweight identity", actual_dw_identity,
                  dw_identity, WEIGHTS);
  const float max_dw_silu =
      nwh_compare("NWH accumulated dweight SiLU", actual_dw_silu, dw_silu,
                  WEIGHTS);
  const float max_db_identity =
      nwh_compare("NWH accumulated dbias identity", actual_db_identity,
                  db_identity, DIM);
  const float max_db_silu =
      nwh_compare("NWH accumulated dbias SiLU", actual_db_silu, db_silu, DIM);

  float no_write[ELEMENTS];
  for (int i = 0; i < ELEMENTS; ++i)
    no_write[i] = kNwhNoWriteSentinel;
  nwh_copy_to(device_no_write_y, no_write, ELEMENTS);
  nwh_expect_cudnn(cudnnCausalConv1dNwhForward(
                       stream0, device_x, device_weight, device_bias,
                       device_no_write_y, BATCH, DIM, SEQ_LEN, KERNEL_SIZE,
                       CUDNN_DATA_FLOAT,
                       (cudnnCausalConv1dActivation_t)99),
                   CUDNN_STATUS_BAD_PARAM, "invalid NWH activation");
  nwh_copy_from(no_write, device_no_write_y, ELEMENTS);
  nwh_check_unchanged("NWH forward output", no_write, ELEMENTS);

  float no_write_dx[ELEMENTS], no_write_dw[WEIGHTS], no_write_db[DIM];
  for (int i = 0; i < ELEMENTS; ++i)
    no_write_dx[i] = kNwhNoWriteSentinel;
  for (int i = 0; i < WEIGHTS; ++i)
    no_write_dw[i] = kNwhNoWriteSentinel;
  for (int i = 0; i < DIM; ++i)
    no_write_db[i] = kNwhNoWriteSentinel;
  nwh_copy_to(device_no_write_dx, no_write_dx, ELEMENTS);
  nwh_copy_to(device_no_write_dw, no_write_dw, WEIGHTS);
  nwh_copy_to(device_no_write_db, no_write_db, DIM);
  nwh_expect_cudnn(cudnnCausalConv1dNwhBackward(
                       stream0, device_x, device_weight, device_bias,
                       device_dy, device_no_write_dx, device_no_write_dw,
                       device_no_write_db, BATCH, DIM, SEQ_LEN, KERNEL_SIZE,
                       CUDNN_DATA_FLOAT, CUDNN_DATA_HALF,
                       CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY),
                   CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE,
                   "unsupported NWH gradient data type");
  nwh_copy_from(no_write_dx, device_no_write_dx, ELEMENTS);
  nwh_copy_from(no_write_dw, device_no_write_dw, WEIGHTS);
  nwh_copy_from(no_write_db, device_no_write_db, DIM);
  nwh_check_unchanged("NWH rejected dx", no_write_dx, ELEMENTS);
  nwh_check_unchanged("NWH rejected dweight", no_write_dw, WEIGHTS);
  nwh_check_unchanged("NWH rejected dbias", no_write_db, DIM);

  printf("causal conv1d NWH RTX fixture passed: B=%d D=%d L=%d K=%d; "
         "max abs errors forward=(%.3g, %.3g), dx=(%.3g, %.3g), "
         "dweight=(%.3g, %.3g), dbias=(%.3g, %.3g)\n",
         BATCH, DIM, SEQ_LEN, KERNEL_SIZE, max_y_identity, max_y_silu,
         max_dx_identity, max_dx_silu, max_dw_identity, max_dw_silu,
         max_db_identity, max_db_silu);

  NWH_CUDA(cudaStreamDestroy(stream1));
  NWH_CUDA(cudaStreamDestroy(stream0));
  NWH_CUDA(cudaFree(device_no_write_db));
  NWH_CUDA(cudaFree(device_no_write_dw));
  NWH_CUDA(cudaFree(device_no_write_dx));
  NWH_CUDA(cudaFree(device_no_write_y));
  NWH_CUDA(cudaFree(device_db_silu));
  NWH_CUDA(cudaFree(device_db_identity));
  NWH_CUDA(cudaFree(device_dw_silu));
  NWH_CUDA(cudaFree(device_dw_identity));
  NWH_CUDA(cudaFree(device_dx_silu));
  NWH_CUDA(cudaFree(device_dx_identity));
  NWH_CUDA(cudaFree(device_y_second_stream));
  NWH_CUDA(cudaFree(device_y_silu));
  NWH_CUDA(cudaFree(device_y_identity));
  NWH_CUDA(cudaFree(device_dy));
  NWH_CUDA(cudaFree(device_bias));
  NWH_CUDA(cudaFree(device_weight));
  NWH_CUDA(cudaFree(device_x));
}

int main(void) {
  run_nwh_regression();
  return EXIT_SUCCESS;
}
