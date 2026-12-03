#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>
#include <cuda_runtime_api.h>
#include <stdbool.h>
#include "cudnn_test_float16.h"

#define NVK_CUDNN_B2B_CAUSAL_ORACLE_NO_MAIN
#include "cudnn_b2b_causal_conv1d_cpu_oracle.c"

#define CUDA(call) do {                                                     \
  cudaError_t status = (call);                                              \
  if (status != cudaSuccess) {                                              \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status));            \
    exit(EXIT_FAILURE);                                                      \
  }                                                                         \
} while (0)
#define CUDNN(call) do {                                                     \
  cudnnStatus_t status = (call);                                             \
  if (status != CUDNN_STATUS_SUCCESS) {                                      \
    fprintf(stderr, "%s: %s (%d)\n", #call, cudnnGetErrorString(status), status); \
    exit(EXIT_FAILURE);                                                      \
  }                                                                         \
} while (0)

static size_t element_width(cudnnDataType_t type) {
  switch (type) {
  case CUDNN_DATA_DOUBLE: return sizeof(double);
  case CUDNN_DATA_FLOAT: return sizeof(float);
  default: return sizeof(uint16_t);
  }
}

static double encode(void *host, size_t index, cudnnDataType_t type, double value) {
  if (type == CUDNN_DATA_DOUBLE)
    return ((double *)host)[index] = value;
  if (type == CUDNN_DATA_FLOAT)
    return ((float *)host)[index] = (float)value;
  uint16_t bits = cudnn_test_encode16(type, (float)value);
  ((uint16_t *)host)[index] = bits;
  return cudnn_test_decode16(type, bits);
}

static double decode(const void *host, size_t index, cudnnDataType_t type) {
  if (type == CUDNN_DATA_DOUBLE)
    return ((const double *)host)[index];
  if (type == CUDNN_DATA_FLOAT)
    return ((const float *)host)[index];
  return cudnn_test_decode16(type, ((const uint16_t *)host)[index]);
}

static void *upload(double *values, size_t count, cudnnDataType_t type) {
  const size_t bytes = count * element_width(type);
  void *device = NULL;
  void *host = malloc(bytes);
  if (!host)
    exit(EXIT_FAILURE);
  for (size_t i = 0; i < count; ++i)
    values[i] = encode(host, i, type, values[i]);
  CUDA(cudaMalloc(&device, bytes));
  CUDA(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
  free(host);
  return device;
}

static double verify(const char *name, const void *device, double *expected,
    size_t count, cudnnDataType_t type, double relative_error,
    double absolute_error, double scale, double initial, bool save_result) {
  const size_t bytes = count * element_width(type);
  void *host = malloc(bytes);
  if (!host)
    exit(EXIT_FAILURE);
  CUDA(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
  double max_error = 0;
  for (size_t i = 0; i < count; ++i) {
    const double got = decode(host, i, type);
    const double goal = initial + scale * expected[i];
    const double error = fabs(got - goal);
    if (!isfinite(got) || error > absolute_error + relative_error * fabs(goal)) {
      fprintf(stderr, "%s type=%d [%zu] GPU %.17g CPU %.17g error %.3g\n",
              name, type, i, got, goal, error);
      exit(EXIT_FAILURE);
    }
    if (error > max_error)
      max_error = error;
    if (save_result)
      expected[i] = got;
  }
  free(host);
  return max_error;
}

static void check_status(cudnnStatus_t status, cudnnStatus_t expected,
                         const char *name) {
  if (status != expected) {
    fprintf(stderr, "%s: status %d, expected %d\n", name, status, expected);
    exit(EXIT_FAILURE);
  }
}

static void run(cudnnDataType_t type, const char *label) {
  double x[X_COUNT], wp[PROJ_WEIGHT_COUNT], wm[MIXER_WEIGHT_COUNT];
  double skip[DIM], dy[OUTPUT_COUNT], y[OUTPUT_COUNT], gated[OUTPUT_COUNT];
  double dx[X_COUNT], dwp[PROJ_WEIGHT_COUNT], dwm[MIXER_WEIGHT_COUNT], db[DIM];
  const cudnnDataType_t grad_type = type == CUDNN_DATA_DOUBLE
      ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT;
  const double relative = type == CUDNN_DATA_BFLOAT16 ? 0.005
      : type == CUDNN_DATA_HALF ? 0.0006
      : type == CUDNN_DATA_FLOAT ? 2e-6 : 5e-14;
  const double absolute = type == CUDNN_DATA_BFLOAT16 ? 1e-7
      : type == CUDNN_DATA_HALF ? 4e-8
      : type == CUDNN_DATA_FLOAT ? 1e-8 : 2e-15;
  const double initial = 0.0625;
  for (int i = 0; i < X_COUNT; ++i)
    x[i] = ((i * 7) % 17 - 8) * 0.063;
  for (int i = 0; i < PROJ_WEIGHT_COUNT; ++i)
    wp[i] = ((i * 5) % 11 - 5) * 0.081;
  for (int i = 0; i < MIXER_WEIGHT_COUNT; ++i)
    wm[i] = ((i * 3) % 9 - 4) * 0.073;
  for (int i = 0; i < DIM; ++i)
    skip[i] = (i - 1) * 0.17;
  for (int i = 0; i < OUTPUT_COUNT; ++i)
    dy[i] = ((i * 11) % 13 - 6) * 0.059;
  for (int i = 0; i < PROJ_WEIGHT_COUNT; ++i)
    dwp[i] = initial;
  for (int i = 0; i < MIXER_WEIGHT_COUNT; ++i)
    dwm[i] = initial;
  for (int i = 0; i < DIM; ++i)
    db[i] = initial;

  void *gx = upload(x, X_COUNT, type);
  void *gwp = upload(wp, PROJ_WEIGHT_COUNT, type);
  void *gwm = upload(wm, MIXER_WEIGHT_COUNT, type);
  void *gs = upload(skip, DIM, type);
  void *gdy = upload(dy, OUTPUT_COUNT, type);
  void *gdwp = upload(dwp, PROJ_WEIGHT_COUNT, grad_type);
  void *gdwm = upload(dwm, MIXER_WEIGHT_COUNT, grad_type);
  void *gdb = upload(db, DIM, grad_type);
  void *gy = NULL, *gyg = NULL, *gdx = NULL;
  CUDA(cudaMalloc(&gy, OUTPUT_COUNT * element_width(type)));
  CUDA(cudaMalloc(&gyg, OUTPUT_COUNT * element_width(type)));
  CUDA(cudaMalloc(&gdx, X_COUNT * element_width(type)));
  cudaStream_t producer = NULL, consumer = NULL;
  cudaEvent_t saved = NULL;
  CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
  CUDA(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
  CUDA(cudaEventCreateWithFlags(&saved, cudaEventDisableTiming));
  forward(x, wp, wm, skip, y, gated);
  CUDNN(cudnnB2BCausalConv1dForward(producer, gx, gwp, gwm, gs, gy, gyg,
      BATCH, DIM, SEQ_LEN, KERNEL_PROJ, KERNEL_MIXER, type));
  CUDA(cudaEventRecord(saved, producer));
  CUDA(cudaStreamWaitEvent(consumer, saved, 0));
  CUDNN(cudnnB2BCausalConv1dBackward(consumer, gx, gwp, gwm, gs, gy, gdy,
      gdx, gdwp, gdwm, gdb, BATCH, DIM, SEQ_LEN, KERNEL_PROJ, KERNEL_MIXER,
      type, grad_type));
  CUDA(cudaStreamSynchronize(consumer));
  const double error_y = verify("y", gy, y, OUTPUT_COUNT, type,
      relative, absolute, 1, 0, true);
  const double error_gated = verify("yGated", gyg, gated, OUTPUT_COUNT, type,
      relative, absolute, 1, 0, false);
  backward_math(x, wp, wm, skip, y, dy, dx, dwp, dwm, db);
  const double error_dx = verify("dx", gdx, dx, X_COUNT, type,
      relative, absolute, 1, 0, false);

  const double parameter_rtol = grad_type == CUDNN_DATA_DOUBLE ? 5e-14 : 1e-6;
  const double parameter_atol = grad_type == CUDNN_DATA_DOUBLE ? 2e-15 : 1e-8;
  (void)verify("dwp", gdwp, dwp, PROJ_WEIGHT_COUNT, grad_type,
      parameter_rtol, parameter_atol, 1, initial, false);
  (void)verify("dwm", gdwm, dwm, MIXER_WEIGHT_COUNT, grad_type,
      parameter_rtol, parameter_atol, 1, initial, false);
  (void)verify("db", gdb, db, DIM, grad_type,
      parameter_rtol, parameter_atol, 1, initial, false);

  check_status(cudnnB2BCausalConv1dForward(consumer, gx, gwp, gwm, gs, gy, gyg,
      BATCH, DIM, SEQ_LEN, 33, KERNEL_MIXER, type),
      CUDNN_STATUS_NOT_SUPPORTED_SHAPE, "projection width");
  check_status(cudnnB2BCausalConv1dBackward(consumer, gx, gwp, gwm, gs, gy, gdy,
      gx, gdwp, gdwm, gdb, BATCH, DIM, SEQ_LEN, KERNEL_PROJ, KERNEL_MIXER,
      type, grad_type), CUDNN_STATUS_BAD_PARAM, "output alias");
  check_status(cudnnB2BCausalConv1dBackward(consumer, gx, gwp, gwm, gs, gy, gdy,
      gdx, gdwp, gdwm, gdb, BATCH, DIM, SEQ_LEN, KERNEL_PROJ, KERNEL_MIXER,
      type, CUDNN_DATA_HALF), CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE,
      "gradient dtype");

  cudaGraph_t graph = NULL;
  cudaGraphExec_t executable = NULL;
  CUDA(cudaStreamBeginCapture(consumer, cudaStreamCaptureModeGlobal));
  CUDNN(cudnnB2BCausalConv1dBackward(consumer, gx, gwp, gwm, gs, gy, gdy,
      gdx, gdwp, gdwm, gdb, BATCH, DIM, SEQ_LEN, KERNEL_PROJ, KERNEL_MIXER,
      type, grad_type));
  CUDA(cudaStreamEndCapture(consumer, &graph));
  CUDA(cudaGraphInstantiateWithFlags(&executable, graph, 0));
  CUDA(cudaGraphLaunch(executable, consumer));
  CUDA(cudaGraphLaunch(executable, consumer));
  CUDA(cudaStreamSynchronize(consumer));
  (void)verify("captured dx", gdx, dx, X_COUNT, type,
      relative, absolute, 1, 0, false);
  (void)verify("accumulated dwp", gdwp, dwp, PROJ_WEIGHT_COUNT, grad_type,
      parameter_rtol, parameter_atol, 3, initial, false);
  (void)verify("accumulated dwm", gdwm, dwm, MIXER_WEIGHT_COUNT, grad_type,
      parameter_rtol, parameter_atol, 3, initial, false);
  (void)verify("accumulated db", gdb, db, DIM, grad_type,
      parameter_rtol, parameter_atol, 3, initial, false);
  CUDA(cudaGraphExecDestroy(executable));
  CUDA(cudaGraphDestroy(graph));
  CUDA(cudaEventDestroy(saved));
  CUDA(cudaStreamDestroy(consumer));
  CUDA(cudaStreamDestroy(producer));
  void *buffers[] = {gx, gwp, gwm, gs, gy, gyg, gdy, gdx, gdwp, gdwm, gdb};
  for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i)
    CUDA(cudaFree(buffers[i]));
  printf("PASS cuDNN B2B %s direct and two graph replays, |error| y %.3g gated %.3g dx %.3g\n",
         label, error_y, error_gated, error_dx);
}

int main(void) {
  verify_gradients();
  CUDNN(cudnnSubquadraticOpsVersionCheck());
  run(CUDNN_DATA_FLOAT, "FP32");
  run(CUDNN_DATA_DOUBLE, "FP64");
  run(CUDNN_DATA_HALF, "FP16");
  run(CUDNN_DATA_BFLOAT16, "BF16");
  puts("B2B causal convolution GPU fixture passed");
  return EXIT_SUCCESS;
}
