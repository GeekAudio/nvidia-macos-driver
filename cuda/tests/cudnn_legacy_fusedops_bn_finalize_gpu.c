/* End-to-end FusedOps BN inference fixture; run only on an available CUDA GPU. */
#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  kChannels = 4,
  kParameterStride = 2,
  kEquivalentStride = 3,
  kParameterSpan = (kChannels - 1) * kParameterStride + 1,
  kEquivalentSpan = (kChannels - 1) * kEquivalentStride + 1
};

static const int kParameterDims[4] = {1, kChannels, 1, 1};
static const int kParameterStrides[4] = {8, kParameterStride, 2, 2};
static const int kEquivalentStrides[4] = {12, kEquivalentStride, 3, 3};
static const int kParameterDims5[5] = {1, kChannels, 1, 1, 1};
static const int kParameterStrides5[5] = {8, kParameterStride, 2, 2, 2};
static const int kEquivalentStrides5[5] = {12, kEquivalentStride, 3, 3, 3};
#define kSentinel (-99.0f)
static const float kScale[kParameterSpan] = {
    -2.0f, kSentinel, 0.5f, kSentinel, 3.0f, kSentinel, -1.5f};
static const float kBias[kParameterSpan] = {
    1.0f, kSentinel, -1.0f, kSentinel, 5.0f, kSentinel, 2.0f};
static const float kMean[kParameterSpan] = {
    2.0f, kSentinel, -4.0f, kSentinel, 0.25f, kSentinel, 1.0f};
static const float kVariance[kParameterSpan] = {
    3.0f, kSentinel, 8.0f, kSentinel, 15.0f, kSentinel, 24.0f};

#define REQUIRE(condition)                                                   \
  do {                                                                       \
    if (!(condition)) {                                                      \
      fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition);          \
      exit(EXIT_FAILURE);                                                    \
    }                                                                        \
  } while (0)

#define CUDA(call)                                                           \
  do {                                                                       \
    const cudaError_t result_ = (call);                                      \
    if (result_ != cudaSuccess) {                                            \
      fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(result_));     \
      exit(EXIT_FAILURE);                                                    \
    }                                                                        \
  } while (0)

#define DNN(call)                                                            \
  do {                                                                       \
    const cudnnStatus_t result_ = (call);                                    \
    if (result_ != CUDNN_STATUS_SUCCESS) {                                   \
      fprintf(stderr, "%s: %d (%s)\n", #call, (int)result_,               \
              cudnnGetErrorString(result_));                                \
      exit(EXIT_FAILURE);                                                    \
    }                                                                        \
  } while (0)

#define EXPECT_DNN(call, expected)                                           \
  do {                                                                       \
    const cudnnStatus_t result_ = (call);                                    \
    if (result_ != (expected)) {                                             \
      fprintf(stderr, "%s: got %d, expected %d\n", #call, (int)result_,   \
              (int)(expected));                                              \
      exit(EXIT_FAILURE);                                                    \
    }                                                                        \
  } while (0)

typedef struct DeviceInputs {
  float *scale;
  float *bias;
  float *mean;
  float *variance;
  float *equivalent_scale;
  float *equivalent_bias;
} DeviceInputs;

static void set_const(cudnnFusedOpsConstParamPack_t pack,
                      cudnnFusedOpsConstParamLabel_t label,
                      const void *value) {
  DNN(cudnnSetFusedOpsConstParamPackAttribute(pack, label, value));
}

static void set_variant(cudnnFusedOpsVariantParamPack_t pack,
                        cudnnFusedOpsVariantParamLabel_t label, void *value) {
  DNN(cudnnSetFusedOpsVariantParamPackAttribute(pack, label, value));
}

static float expected_scale(size_t channel, float epsilon) {
  const size_t offset = channel * kParameterStride;
  return kScale[offset] / sqrtf(kVariance[offset] + epsilon);
}

static float expected_bias(size_t channel, float epsilon) {
  const size_t offset = channel * kParameterStride;
  const float eqscale = expected_scale(channel, epsilon);
  return kBias[offset] - kMean[offset] * eqscale;
}

static void check_close(const char *label, size_t index, float actual,
                        float expected) {
  const float tolerance = 2.0e-6f * (1.0f + fabsf(expected));
  if (!isfinite(actual) || fabsf(actual - expected) > tolerance) {
    fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", label, index,
            (double)actual, (double)expected);
    exit(EXIT_FAILURE);
  }
}

static void check_padding(const char *label, const float *values) {
  for (size_t index = 0; index < kEquivalentSpan; ++index) {
    if (index % kEquivalentStride != 0 && values[index] != kSentinel) {
      fprintf(stderr, "%s padding[%zu] was modified: %.9g\n", label, index,
              (double)values[index]);
      exit(EXIT_FAILURE);
    }
  }
}

static void run_numerical_case(cudnnHandle_t handle, const DeviceInputs *device,
                               int write_scale, int write_bias,
                               double epsilon, cudnnBatchNormMode_t mode,
                               int rank) {
  cudnnTensorDescriptor_t parameter_desc = NULL;
  cudnnTensorDescriptor_t equivalent_desc = NULL;
  cudnnFusedOpsConstParamPack_t constants = NULL;
  cudnnFusedOpsPlan_t plan = NULL;
  cudnnFusedOpsVariantParamPack_t variant = NULL;
  cudnnFusedOpsPointerPlaceHolder_t aligned = CUDNN_PTR_ELEM_ALIGNED;
  cudnnFusedOpsPointerPlaceHolder_t null_pointer = CUDNN_PTR_NULL;
  size_t workspace_size = ~(size_t)0;
  float scale_got[kEquivalentSpan], bias_got[kEquivalentSpan];

  for (size_t index = 0; index < kEquivalentSpan; ++index) {
    scale_got[index] = kSentinel;
    bias_got[index] = kSentinel;
  }
  CUDA(cudaMemcpy(device->equivalent_scale, scale_got, sizeof(scale_got),
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device->equivalent_bias, bias_got, sizeof(bias_got),
                  cudaMemcpyHostToDevice));

  DNN(cudnnCreateTensorDescriptor(&parameter_desc));
  DNN(cudnnSetTensorNdDescriptor(
      parameter_desc, CUDNN_DATA_FLOAT, rank,
      rank == 4 ? kParameterDims : kParameterDims5,
      rank == 4 ? kParameterStrides : kParameterStrides5));
  DNN(cudnnCreateTensorDescriptor(&equivalent_desc));
  DNN(cudnnSetTensorNdDescriptor(
      equivalent_desc, CUDNN_DATA_FLOAT, rank,
      rank == 4 ? kParameterDims : kParameterDims5,
      rank == 4 ? kEquivalentStrides : kEquivalentStrides5));
  DNN(cudnnCreateFusedOpsConstParamPack(
      &constants, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  set_const(constants, CUDNN_PARAM_BN_MODE, &mode);
  set_const(constants, CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC, parameter_desc);
  set_const(constants, CUDNN_PARAM_BN_EQSCALEBIAS_DESC, equivalent_desc);
  set_const(constants, CUDNN_PARAM_BN_SCALE_PLACEHOLDER, &aligned);
  set_const(constants, CUDNN_PARAM_BN_BIAS_PLACEHOLDER, &aligned);
  set_const(constants, CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, &aligned);
  set_const(constants, CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER, &aligned);
  set_const(constants, CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER,
            write_scale ? &aligned : &null_pointer);
  set_const(constants, CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER,
            write_bias ? &aligned : &null_pointer);

  int is_null = 0;
  cudnnBatchNormMode_t read_mode = CUDNN_BATCHNORM_PER_ACTIVATION;
  DNN(cudnnGetFusedOpsConstParamPackAttribute(
      constants, CUDNN_PARAM_BN_MODE, &read_mode, &is_null));
  REQUIRE(!is_null && read_mode == mode);
  cudnnFusedOpsPointerPlaceHolder_t read_placeholder = CUDNN_PTR_NULL;
  DNN(cudnnGetFusedOpsConstParamPackAttribute(
      constants, CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, &read_placeholder,
      &is_null));
  REQUIRE(is_null == !write_scale);
  REQUIRE(read_placeholder == (write_scale ? aligned : null_pointer));
  cudnnTensorDescriptor_t copied_parameter_desc = NULL;
  DNN(cudnnCreateTensorDescriptor(&copied_parameter_desc));
  DNN(cudnnGetFusedOpsConstParamPackAttribute(
      constants, CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC,
      copied_parameter_desc, &is_null));
  REQUIRE(!is_null);
  cudnnDataType_t copied_type = CUDNN_DATA_FLOAT;
  int copied_rank = 0;
  int copied_dims[5] = {0};
  int copied_strides[5] = {0};
  DNN(cudnnGetTensorNdDescriptor(copied_parameter_desc, 5, &copied_type,
                                 &copied_rank, copied_dims, copied_strides));
  REQUIRE(copied_type == CUDNN_DATA_FLOAT && copied_rank == rank);
  REQUIRE(copied_dims[1] == kChannels &&
          copied_strides[1] == kParameterStride);
  DNN(cudnnDestroyTensorDescriptor(copied_parameter_desc));

  DNN(cudnnCreateFusedOpsPlan(
      &plan, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  DNN(cudnnMakeFusedOpsPlan(handle, plan, constants, &workspace_size));
  REQUIRE(workspace_size == 0);

  DNN(cudnnCreateFusedOpsVariantParamPack(
      &variant, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  set_variant(variant, CUDNN_PTR_BN_SCALE, device->scale);
  set_variant(variant, CUDNN_PTR_BN_BIAS, device->bias);
  set_variant(variant, CUDNN_PTR_BN_RUNNING_MEAN, device->mean);
  set_variant(variant, CUDNN_PTR_BN_RUNNING_VAR, device->variance);
  set_variant(variant, CUDNN_PTR_BN_EQSCALE,
              write_scale ? device->equivalent_scale : NULL);
  set_variant(variant, CUDNN_PTR_BN_EQBIAS,
              write_bias ? device->equivalent_bias : NULL);
  DNN(cudnnSetFusedOpsVariantParamPackAttribute(
      variant, CUDNN_SCALAR_DOUBLE_BN_EPSILON, &epsilon));
  void *read_scale_pointer = NULL;
  double read_epsilon = -1.0;
  DNN(cudnnGetFusedOpsVariantParamPackAttribute(
      variant, CUDNN_PTR_BN_SCALE, &read_scale_pointer));
  DNN(cudnnGetFusedOpsVariantParamPackAttribute(
      variant, CUDNN_SCALAR_DOUBLE_BN_EPSILON, &read_epsilon));
  REQUIRE(read_scale_pointer == device->scale && read_epsilon == epsilon);

  DNN(cudnnFusedOpsExecute(handle, plan, variant));
  CUDA(cudaDeviceSynchronize());
  if (write_scale) {
    CUDA(cudaMemcpy(scale_got, device->equivalent_scale, sizeof(scale_got),
                    cudaMemcpyDeviceToHost));
    for (size_t channel = 0; channel < kChannels; ++channel)
      check_close("eqscale", channel * kEquivalentStride,
                  scale_got[channel * kEquivalentStride],
                  expected_scale(channel, (float)epsilon));
    check_padding("eqscale", scale_got);
  }
  if (write_bias) {
    CUDA(cudaMemcpy(bias_got, device->equivalent_bias, sizeof(bias_got),
                    cudaMemcpyDeviceToHost));
    for (size_t channel = 0; channel < kChannels; ++channel)
      check_close("eqbias", channel * kEquivalentStride,
                  bias_got[channel * kEquivalentStride],
                  expected_bias(channel, (float)epsilon));
    check_padding("eqbias", bias_got);
  }

  DNN(cudnnDestroyFusedOpsVariantParamPack(variant));
  DNN(cudnnDestroyFusedOpsPlan(plan));
  DNN(cudnnDestroyFusedOpsConstParamPack(constants));
  DNN(cudnnDestroyTensorDescriptor(equivalent_desc));
  DNN(cudnnDestroyTensorDescriptor(parameter_desc));
}

static void check_plan_and_status_edges(cudnnHandle_t handle) {
  cudnnFusedOpsPlan_t unmade = NULL;
  cudnnFusedOpsVariantParamPack_t variant = NULL;
  cudnnFusedOpsConstParamPack_t constants = NULL;
  cudnnFusedOpsPlan_t plan = NULL;
  cudnnBatchNormMode_t unsupported_mode = CUDNN_BATCHNORM_PER_ACTIVATION;
  double negative_epsilon = -1.0;
  size_t workspace_size = ~(size_t)0;

  DNN(cudnnCreateFusedOpsPlan(
      &unmade, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  DNN(cudnnCreateFusedOpsVariantParamPack(
      &variant, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  EXPECT_DNN(cudnnFusedOpsExecute(handle, unmade, variant),
             CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED);
  DNN(cudnnDestroyFusedOpsVariantParamPack(variant));
  DNN(cudnnDestroyFusedOpsPlan(unmade));

  DNN(cudnnCreateFusedOpsVariantParamPack(
      &variant, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  EXPECT_DNN(cudnnSetFusedOpsVariantParamPackAttribute(
                 variant, CUDNN_SCALAR_DOUBLE_BN_EPSILON,
                 &negative_epsilon),
             CUDNN_STATUS_BAD_PARAM);
  DNN(cudnnDestroyFusedOpsVariantParamPack(variant));

  DNN(cudnnCreateFusedOpsConstParamPack(
      &constants, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  int is_null = 0;
  cudnnFusedOpsPointerPlaceHolder_t default_placeholder = CUDNN_PTR_ELEM_ALIGNED;
  DNN(cudnnGetFusedOpsConstParamPackAttribute(
      constants, CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER,
      &default_placeholder, &is_null));
  REQUIRE(is_null == 1 && default_placeholder == CUDNN_PTR_NULL);
  DNN(cudnnSetFusedOpsConstParamPackAttribute(
      constants, CUDNN_PARAM_BN_MODE, &unsupported_mode));
  DNN(cudnnCreateFusedOpsPlan(
      &plan, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  EXPECT_DNN(cudnnMakeFusedOpsPlan(handle, plan, constants, &workspace_size),
             CUDNN_STATUS_NOT_SUPPORTED);
  REQUIRE(workspace_size == 0);
  DNN(cudnnDestroyFusedOpsPlan(plan));
  DNN(cudnnDestroyFusedOpsConstParamPack(constants));

  DNN(cudnnCreateFusedOpsConstParamPack(
      &constants, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  DNN(cudnnSetFusedOpsConstParamPackAttribute(
      constants, CUDNN_PARAM_BN_MODE,
      &(cudnnBatchNormMode_t){CUDNN_BATCHNORM_SPATIAL}));
  DNN(cudnnCreateFusedOpsPlan(
      &plan, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  DNN(cudnnMakeFusedOpsPlan(handle, plan, constants, &workspace_size));
  REQUIRE(workspace_size == 0);
  DNN(cudnnCreateFusedOpsVariantParamPack(
      &variant, CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE));
  double default_epsilon = -1.0;
  DNN(cudnnGetFusedOpsVariantParamPackAttribute(
      variant, CUDNN_SCALAR_DOUBLE_BN_EPSILON, &default_epsilon));
  REQUIRE(default_epsilon == CUDNN_BN_MIN_EPSILON);
  /* With both optional outputs absent, execution is an empty plan. */
  DNN(cudnnFusedOpsExecute(handle, plan, variant));
  DNN(cudnnDestroyFusedOpsVariantParamPack(variant));
  DNN(cudnnDestroyFusedOpsPlan(plan));
  DNN(cudnnDestroyFusedOpsConstParamPack(constants));
}

int main(void) {
  cudnnHandle_t handle = NULL;
  DeviceInputs device = {0};
  DNN(cudnnCreate(&handle));

  CUDA(cudaMalloc((void **)&device.scale, sizeof(kScale)));
  CUDA(cudaMalloc((void **)&device.bias, sizeof(kBias)));
  CUDA(cudaMalloc((void **)&device.mean, sizeof(kMean)));
  CUDA(cudaMalloc((void **)&device.variance, sizeof(kVariance)));
  CUDA(cudaMalloc((void **)&device.equivalent_scale,
                  kEquivalentSpan * sizeof(float)));
  CUDA(cudaMalloc((void **)&device.equivalent_bias,
                  kEquivalentSpan * sizeof(float)));
  CUDA(cudaMemcpy(device.scale, kScale, sizeof(kScale),
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device.bias, kBias, sizeof(kBias),
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device.mean, kMean, sizeof(kMean),
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(device.variance, kVariance, sizeof(kVariance),
                  cudaMemcpyHostToDevice));

  run_numerical_case(handle, &device, 1, 1, 1.0,
                     CUDNN_BATCHNORM_SPATIAL, 4);
  run_numerical_case(handle, &device, 1, 0, 0.0,
                     CUDNN_BATCHNORM_SPATIAL, 4);
  run_numerical_case(handle, &device, 0, 1, 1.0,
                     CUDNN_BATCHNORM_SPATIAL_PERSISTENT, 5);
  check_plan_and_status_edges(handle);

  CUDA(cudaFree(device.equivalent_bias));
  CUDA(cudaFree(device.equivalent_scale));
  CUDA(cudaFree(device.variance));
  CUDA(cudaFree(device.mean));
  CUDA(cudaFree(device.bias));
  CUDA(cudaFree(device.scale));
  DNN(cudnnDestroy(handle));
  puts("cuDNN FusedOps BN finalize GPU numerical and status fixture passed");
  return EXIT_SUCCESS;
}
