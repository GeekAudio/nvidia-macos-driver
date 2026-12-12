#include "include/cudnn.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"

enum { NORMALIZATION_DESCRIPTOR_CAPACITY = 8 };

typedef struct {
  cudnnDataType_t data_type;
  int rank;
  int dimensions[NORMALIZATION_DESCRIPTOR_CAPACITY];
  int strides[NORMALIZATION_DESCRIPTOR_CAPACITY];
} NormalizationTensorView;

static cudnnStatus_t normalization_map_config(
    cudnnNormMode_t mode, cudnnNormOps_t ops, cudnnNormAlgo_t algo,
    int group_count, cudnnBatchNormMode_t *batchnorm_mode) {
  if (!batchnorm_mode || group_count != 1)
    return CUDNN_STATUS_BAD_PARAM;

  switch (mode) {
  case CUDNN_NORM_PER_ACTIVATION:
    *batchnorm_mode = CUDNN_BATCHNORM_PER_ACTIVATION;
    break;
  case CUDNN_NORM_PER_CHANNEL:
    *batchnorm_mode = CUDNN_BATCHNORM_SPATIAL;
    break;
  default:
    return CUDNN_STATUS_BAD_PARAM;
  }

  switch (ops) {
  case CUDNN_NORM_OPS_NORM:
    break;
  case CUDNN_NORM_OPS_NORM_ACTIVATION:
  case CUDNN_NORM_OPS_NORM_ADD_ACTIVATION:
    return CUDNN_STATUS_NOT_SUPPORTED;
  default:
    return CUDNN_STATUS_BAD_PARAM;
  }

  switch (algo) {
  case CUDNN_NORM_ALGO_STANDARD:
    return CUDNN_STATUS_SUCCESS;
  case CUDNN_NORM_ALGO_PERSIST:
    return CUDNN_STATUS_NOT_SUPPORTED;
  default:
    return CUDNN_STATUS_BAD_PARAM;
  }
}

static cudnnStatus_t normalization_read_tensor(
    const cudnnTensorDescriptor_t descriptor, NormalizationTensorView *view) {
  if (!descriptor || !view)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnStatus_t status = cudnnGetTensorNdDescriptor(
      descriptor, NORMALIZATION_DESCRIPTOR_CAPACITY, &view->data_type,
      &view->rank, view->dimensions, view->strides);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (view->rank != 4 && view->rank != 5)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

/* The mapped BatchNorm kernel uses one parameter stride for scale, bias,
 * running/saved statistics, and their gradients. Preserve correctness by
 * admitting only identical rank-4 or rank-5 descriptors for the Norm
 * parameter sets. */
static cudnnStatus_t normalization_check_parameter_descriptors(
    const cudnnTensorDescriptor_t scale_bias_desc,
    const cudnnTensorDescriptor_t mean_var_desc) {
  NormalizationTensorView scale_bias, mean_var;
  cudnnStatus_t status = normalization_read_tensor(scale_bias_desc, &scale_bias);
  if (status == CUDNN_STATUS_SUCCESS)
    status = normalization_read_tensor(mean_var_desc, &mean_var);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (scale_bias.data_type != mean_var.data_type)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (scale_bias.rank != mean_var.rank)
    return CUDNN_STATUS_BAD_PARAM;
  for (int axis = 0; axis < scale_bias.rank; ++axis) {
    if (scale_bias.dimensions[axis] != mean_var.dimensions[axis])
      return CUDNN_STATUS_BAD_PARAM;
    if (scale_bias.strides[axis] != mean_var.strides[axis])
      return CUDNN_STATUS_NOT_SUPPORTED;
  }
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnNormalizationForwardInference(
    cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t norm_ops,
    cudnnNormAlgo_t algo, const void *alpha, const void *beta,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t scale_bias_desc, const void *scale,
    const void *bias, const cudnnTensorDescriptor_t mean_var_desc,
    const void *estimated_mean, const void *estimated_variance,
    const cudnnTensorDescriptor_t z_desc, const void *z,
    cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t y_desc, void *y, double epsilon,
    int group_count) {
  NVK_CUDNN_API_GUARD();
  (void)z_desc;
  (void)z;
  (void)activation_desc;
  cudnnBatchNormMode_t batchnorm_mode;
  cudnnStatus_t status = normalization_map_config(
      mode, norm_ops, algo, group_count, &batchnorm_mode);
  if (status == CUDNN_STATUS_SUCCESS)
    status = normalization_check_parameter_descriptors(scale_bias_desc,
                                                        mean_var_desc);
  if (status == CUDNN_STATUS_SUCCESS)
    status = cudnnBatchNormalizationForwardInference(handle, batchnorm_mode,
        alpha, beta, x_desc, x, y_desc, y, scale_bias_desc, scale, bias,
        estimated_mean, estimated_variance, epsilon);
  nvk_cudnn_error_record(status, "cudnnNormalizationForwardInference", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetNormalizationForwardTrainingWorkspaceSize(
    cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t norm_ops,
    cudnnNormAlgo_t algo, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t z_desc,
    const cudnnTensorDescriptor_t y_desc,
    const cudnnTensorDescriptor_t scale_bias_desc,
    const cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t mean_var_desc, size_t *size_in_bytes,
    int group_count) {
  NVK_CUDNN_API_GUARD();
  (void)z_desc;
  (void)activation_desc;
  cudnnBatchNormMode_t batchnorm_mode;
  cudnnStatus_t status = normalization_map_config(
      mode, norm_ops, algo, group_count, &batchnorm_mode);
  if (status == CUDNN_STATUS_SUCCESS)
    status = normalization_check_parameter_descriptors(scale_bias_desc,
                                                        mean_var_desc);
  if (status == CUDNN_STATUS_SUCCESS)
    status = cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(handle,
        batchnorm_mode, CUDNN_BATCHNORM_OPS_BN, x_desc, NULL, y_desc,
        scale_bias_desc, NULL, size_in_bytes);
  nvk_cudnn_error_record(status,
      "cudnnGetNormalizationForwardTrainingWorkspaceSize", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetNormalizationBackwardWorkspaceSize(
    cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t norm_ops,
    cudnnNormAlgo_t algo, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t y_desc,
    const cudnnTensorDescriptor_t dy_desc,
    const cudnnTensorDescriptor_t dz_desc,
    const cudnnTensorDescriptor_t dx_desc,
    const cudnnTensorDescriptor_t dscale_bias_desc,
    const cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t mean_var_desc, size_t *size_in_bytes,
    int group_count) {
  NVK_CUDNN_API_GUARD();
  (void)activation_desc;
  cudnnBatchNormMode_t batchnorm_mode;
  cudnnStatus_t status = normalization_map_config(
      mode, norm_ops, algo, group_count, &batchnorm_mode);
  if (status == CUDNN_STATUS_SUCCESS)
    status = normalization_check_parameter_descriptors(dscale_bias_desc,
                                                        mean_var_desc);
  if (status == CUDNN_STATUS_SUCCESS)
    status = cudnnGetBatchNormalizationBackwardExWorkspaceSize(handle,
        batchnorm_mode, CUDNN_BATCHNORM_OPS_BN, x_desc, y_desc, dy_desc,
        dz_desc, dx_desc, dscale_bias_desc, NULL, size_in_bytes);
  nvk_cudnn_error_record(status,
      "cudnnGetNormalizationBackwardWorkspaceSize", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetNormalizationTrainingReserveSpaceSize(
    cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t norm_ops,
    cudnnNormAlgo_t algo,
    const cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t x_desc, size_t *size_in_bytes,
    int group_count) {
  NVK_CUDNN_API_GUARD();
  (void)activation_desc;
  cudnnBatchNormMode_t batchnorm_mode;
  cudnnStatus_t status = normalization_map_config(
      mode, norm_ops, algo, group_count, &batchnorm_mode);
  if (status == CUDNN_STATUS_SUCCESS)
    status = cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
        handle, batchnorm_mode, CUDNN_BATCHNORM_OPS_BN, NULL, x_desc,
        size_in_bytes);
  nvk_cudnn_error_record(status,
      "cudnnGetNormalizationTrainingReserveSpaceSize", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnNormalizationForwardTraining(
    cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t norm_ops,
    cudnnNormAlgo_t algo, const void *alpha, const void *beta,
    const cudnnTensorDescriptor_t x_desc, const void *x_data,
    const cudnnTensorDescriptor_t scale_bias_desc, const void *scale,
    const void *bias, double average_factor,
    const cudnnTensorDescriptor_t mean_var_desc, void *running_mean,
    void *running_variance, double epsilon, void *saved_mean,
    void *saved_inverse, cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t z_desc, const void *z_data,
    const cudnnTensorDescriptor_t y_desc, void *y_data, void *workspace,
    size_t workspace_size_in_bytes, void *reserve_space,
    size_t reserve_space_size_in_bytes, int group_count) {
  NVK_CUDNN_API_GUARD();
  (void)activation_desc;
  (void)z_desc;
  (void)z_data;
  cudnnBatchNormMode_t batchnorm_mode;
  cudnnStatus_t status = normalization_map_config(
      mode, norm_ops, algo, group_count, &batchnorm_mode);
  if (status == CUDNN_STATUS_SUCCESS)
    status = normalization_check_parameter_descriptors(scale_bias_desc,
                                                        mean_var_desc);
  if (status == CUDNN_STATUS_SUCCESS)
    status = cudnnBatchNormalizationForwardTrainingEx(handle, batchnorm_mode,
        CUDNN_BATCHNORM_OPS_BN, alpha, beta, x_desc, x_data, NULL, NULL,
        y_desc, y_data, scale_bias_desc, scale, bias, average_factor,
        running_mean, running_variance, epsilon, saved_mean, saved_inverse,
        NULL, workspace, workspace_size_in_bytes, reserve_space,
        reserve_space_size_in_bytes);
  nvk_cudnn_error_record(status, "cudnnNormalizationForwardTraining", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnNormalizationBackward(
    cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t norm_ops,
    cudnnNormAlgo_t algo, const void *alpha_data, const void *beta_data,
    const void *alpha_parameter, const void *beta_parameter,
    const cudnnTensorDescriptor_t x_desc, const void *x_data,
    const cudnnTensorDescriptor_t y_desc, const void *y_data,
    const cudnnTensorDescriptor_t dy_desc, const void *dy_data,
    const cudnnTensorDescriptor_t dz_desc, void *dz_data,
    const cudnnTensorDescriptor_t dx_desc, void *dx_data,
    const cudnnTensorDescriptor_t dscale_bias_desc, const void *scale,
    const void *bias, void *dscale, void *dbias, double epsilon,
    const cudnnTensorDescriptor_t mean_var_desc, const void *saved_mean,
    const void *saved_inverse, cudnnActivationDescriptor_t activation_desc,
    void *workspace, size_t workspace_size_in_bytes, void *reserve_space,
    size_t reserve_space_size_in_bytes, int group_count) {
  NVK_CUDNN_API_GUARD();
  (void)bias;
  (void)activation_desc;
  cudnnBatchNormMode_t batchnorm_mode;
  cudnnStatus_t status = normalization_map_config(
      mode, norm_ops, algo, group_count, &batchnorm_mode);
  if (status == CUDNN_STATUS_SUCCESS)
    status = normalization_check_parameter_descriptors(dscale_bias_desc,
                                                        mean_var_desc);
  if (status == CUDNN_STATUS_SUCCESS)
    status = cudnnBatchNormalizationBackwardEx(handle, batchnorm_mode,
        CUDNN_BATCHNORM_OPS_BN, alpha_data, beta_data, alpha_parameter,
        beta_parameter, x_desc, x_data, y_desc, y_data, dy_desc, dy_data,
        dz_desc, dz_data, dx_desc, dx_data, dscale_bias_desc, scale, NULL,
        dscale, dbias, epsilon, saved_mean, saved_inverse, NULL, workspace,
        workspace_size_in_bytes, reserve_space, reserve_space_size_in_bytes);
  nvk_cudnn_error_record(status, "cudnnNormalizationBackward", NULL);
  return status;
}
