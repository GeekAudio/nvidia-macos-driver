#define _DARWIN_C_SOURCE 1
#include "cudnn_backend_internal.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_reduce_internal.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define NVK_CUDNN_BACKEND_MAGIC UINT64_C(0x4e564b43444e4e39)
#define NVK_CUDNN_MAX_TENSOR_RANK CUDNN_DIM_MAX
#define NVK_CUDNN_MAX_SPATIAL_RANK 6

typedef struct nvk_cudnn_attribute_schema {
  cudnnBackendAttributeType_t type;
  int64_t minimum_count;
  int64_t maximum_count;
  bool writable;
} nvk_cudnn_attribute_schema;

static pthread_mutex_t g_backend_registry_lock = PTHREAD_MUTEX_INITIALIZER;
static struct cudnnBackendDescriptorStruct *g_backend_descriptors;
static size_t g_backend_descriptor_count;

static struct cudnnBackendDescriptorStruct *find_descriptor_unlocked(
    cudnnBackendDescriptor_t descriptor)
{
  for (struct cudnnBackendDescriptorStruct *entry = g_backend_descriptors;
       entry; entry = entry->next) {
    if ((cudnnBackendDescriptor_t)entry == descriptor)
      return entry;
  }
  return NULL;
}

static bool descriptor_type_is_valid(cudnnBackendDescriptorType_t type)
{
  return type >= CUDNN_BACKEND_POINTWISE_DESCRIPTOR &&
         type <= CUDNN_BACKEND_OPERATION_ROPE_BWD_DESCRIPTOR;
}

static bool descriptor_has_attribute(cudnnBackendDescriptorType_t type,
                                     cudnnBackendAttributeName_t name)
{
  switch (type) {
  case CUDNN_BACKEND_POINTWISE_DESCRIPTOR:
    return name >= CUDNN_ATTR_POINTWISE_MODE &&
           name <= CUDNN_ATTR_POINTWISE_AXIS;
  case CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR:
    return name >= CUDNN_ATTR_CONVOLUTION_COMP_TYPE &&
           name <= CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS;
  case CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR:
    return name >= CUDNN_ATTR_ENGINEHEUR_MODE &&
           name <= CUDNN_ATTR_ENGINEHEUR_SHARED_MEMORY_LIMIT;
  case CUDNN_BACKEND_ENGINECFG_DESCRIPTOR:
    return name >= CUDNN_ATTR_ENGINECFG_ENGINE &&
           name <= CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED;
  case CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR:
    return name >= CUDNN_ATTR_EXECUTION_PLAN_HANDLE &&
           name <= CUDNN_ATTR_EXECUTION_PLAN_CUDA_GRAPH_RETENTION;
  case CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR:
    return name >= CUDNN_ATTR_INTERMEDIATE_INFO_UNIQUE_ID &&
           name <= CUDNN_ATTR_INTERMEDIATE_INFO_DEPENDENT_ATTRIBUTES;
  case CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR:
    return name >= CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE &&
           name <= CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE;
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA &&
           name <= CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y;
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA &&
           name <= CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY;
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA &&
           name <= CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY;
  case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR &&
           name <= CUDNN_ATTR_OPERATION_POINTWISE_TDESC;
  case CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR:
    return (name >= CUDNN_ATTR_OPERATIONGRAPH_HANDLE &&
            name <= CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED) ||
           name == CUDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED;
  case CUDNN_BACKEND_TENSOR_DESCRIPTOR:
    return name >= CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT &&
           name <= CUDNN_ATTR_TENSOR_RAGGED_OFFSET_MULTIPLIER;
  case CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR:
    return (name >= CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS &&
            name <= CUDNN_ATTR_VARIANT_PACK_WORKSPACE) ||
           (name >= CUDNN_ATTR_VARIANT_PACK_OVERRIDE_UNIQUE_IDS &&
            name <= CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES);
  case CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR:
    return name >= CUDNN_ATTR_KNOB_INFO_TYPE &&
           name <= CUDNN_ATTR_KNOB_INFO_STRIDE;
  case CUDNN_BACKEND_ENGINE_DESCRIPTOR:
    return name >= CUDNN_ATTR_ENGINE_OPERATION_GRAPH &&
           name <= CUDNN_ATTR_ENGINE_SHARED_MEMORY_LIMIT;
  case CUDNN_BACKEND_RESAMPLE_DESCRIPTOR:
    return name >= CUDNN_ATTR_RESAMPLE_MODE && name <= CUDNN_ATTR_RESAMPLE_PADDING_MODE;
  case CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR:
    return (name >= CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC &&
            name <= CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA) ||
           name == CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC;
  case CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC &&
           name <= CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC;
  case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_NORM_FWD_MODE &&
           name <= CUDNN_ATTR_OPERATION_NORM_FWD_YDESC;
  case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_NORM_BWD_MODE &&
           name <= CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC;
  case CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR:
    return (name >= CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC &&
            name <= CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC) ||
           (name >= CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC &&
            name <= CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_PROBABILITY);
  case CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR:
    return (name >= CUDNN_ATTR_OPERATION_SDPA_BWD_QDESC &&
            name <= CUDNN_ATTR_OPERATION_SDPA_BWD_DSINK_DESC) ||
           (name >= CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH &&
            name <= CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_OUTPUT_UID) ||
           (name >= CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SEED_DESC &&
            name <= CUDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_DESC);
  case CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC &&
           name <= CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE;
  case CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_SOFTMAX_XDESC &&
           name <= CUDNN_ATTR_OPERATION_SOFTMAX_STATS_LOG2;
  case CUDNN_BACKEND_RNG_DESCRIPTOR:
    return name >= CUDNN_ATTR_RNG_DISTRIBUTION &&
           name <= CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY;
  case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_RNG_YDESC &&
           name <= CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC;
  case CUDNN_BACKEND_REDUCTION_DESCRIPTOR:
    return name >= CUDNN_ATTR_REDUCTION_OPERATOR &&
           name <= CUDNN_ATTR_REDUCTION_IS_DETERMINISTIC;
  case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_REDUCTION_XDESC &&
           name <= CUDNN_ATTR_OPERATION_REDUCTION_DESC;
  case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR:
    return name >= CUDNN_ATTR_OPERATION_RESHAPE_XDESC &&
           name <= CUDNN_ATTR_OPERATION_RESHAPE_MODE;
  case CUDNN_BACKEND_MATMUL_DESCRIPTOR:
    return name == CUDNN_ATTR_MATMUL_COMP_TYPE ||
           name == CUDNN_ATTR_MATMUL_PADDING_VALUE;
  case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR:
    return (name >= CUDNN_ATTR_OPERATION_MATMUL_ADESC &&
            name <= CUDNN_ATTR_OPERATION_MATMUL_DESC) ||
           (name >= CUDNN_ATTR_OPERATION_MATMUL_GEMM_M_OVERRIDE_DESC &&
            name <= CUDNN_ATTR_OPERATION_MATMUL_GEMM_K_OVERRIDE_DESC);
  case CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR:
    return name >= CUDNN_ATTR_KERNEL_CACHE_OPERATION_GRAPH &&
           name <= CUDNN_ATTR_KERNEL_CACHE_ENTRY_COUNT;
  case CUDNN_BACKEND_DEVICEPROP_DESCRIPTOR:
    return name >= CUDNN_ATTR_DEVICEPROP_DEVICE_ID &&
           name <= CUDNN_ATTR_DEVICEPROP_JSON_REPRESENTATION;
  default:
    return false;
  }
}

static bool get_attribute_schema(cudnnBackendAttributeName_t name,
                                 nvk_cudnn_attribute_schema *schema)
{
  if (!schema)
    return false;
  schema->minimum_count = 1;
  schema->maximum_count = 1;
  schema->writable = true;
  switch (name) {
  case CUDNN_ATTR_OPERATION_NORM_FWD_MODE:
  case CUDNN_ATTR_OPERATION_NORM_BWD_MODE:
    schema->type = CUDNN_TYPE_NORM_MODE;
    break;
  case CUDNN_ATTR_OPERATION_NORM_FWD_PHASE:
    schema->type = CUDNN_TYPE_NORM_FWD_PHASE;
    break;
  case CUDNN_ATTR_RESAMPLE_MODE:
    schema->type = CUDNN_TYPE_RESAMPLE_MODE;
    break;
  case CUDNN_ATTR_RESAMPLE_PADDING_MODE:
    schema->type = CUDNN_TYPE_PADDING_MODE;
    break;
  case CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS:
    schema->type = CUDNN_TYPE_INT64;
    break;
  case CUDNN_ATTR_RESAMPLE_POST_PADDINGS:
  case CUDNN_ATTR_RESAMPLE_PRE_PADDINGS:
  case CUDNN_ATTR_RESAMPLE_STRIDES:
  case CUDNN_ATTR_RESAMPLE_WINDOW_DIMS:
    schema->type = CUDNN_TYPE_FRACTION;
    schema->maximum_count = NVK_CUDNN_MAX_SPATIAL_RANK;
    break;
  case CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE:
  case CUDNN_ATTR_POINTWISE_MODE:
    schema->type = CUDNN_TYPE_POINTWISE_MODE;
    break;
  case CUDNN_ATTR_RNG_NORMAL_DIST_MEAN:
  case CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION:
  case CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM:
  case CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM:
  case CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY:
    schema->type = CUDNN_TYPE_DOUBLE;
    break;
  case CUDNN_ATTR_RNG_DISTRIBUTION:
    schema->type = CUDNN_TYPE_RNG_DISTRIBUTION;
    break;
  case CUDNN_ATTR_REDUCTION_OPERATOR:
    schema->type = CUDNN_TYPE_REDUCTION_OPERATOR_TYPE;
    break;
  case CUDNN_ATTR_OPERATION_RESHAPE_MODE:
    schema->type = CUDNN_TYPE_RESHAPE_MODE;
    break;
  case CUDNN_ATTR_RESAMPLE_COMP_TYPE:
  case CUDNN_ATTR_POINTWISE_MATH_PREC:
  case CUDNN_ATTR_CONVOLUTION_COMP_TYPE:
  case CUDNN_ATTR_TENSOR_DATA_TYPE:
  case CUDNN_ATTR_MATMUL_COMP_TYPE:
  case CUDNN_ATTR_REDUCTION_COMP_TYPE:
    schema->type = CUDNN_TYPE_DATA_TYPE;
    break;
  case CUDNN_ATTR_RESAMPLE_NAN_PROPAGATION:
  case CUDNN_ATTR_POINTWISE_NAN_PROPAGATION:
    schema->type = CUDNN_TYPE_NAN_PROPOGATION;
    break;
  case CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP:
  case CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP:
  case CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE:
  case CUDNN_ATTR_POINTWISE_ELU_ALPHA:
  case CUDNN_ATTR_POINTWISE_SOFTPLUS_BETA:
  case CUDNN_ATTR_POINTWISE_SWISH_BETA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA:
  case CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA:
  case CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA:
  case CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1:
  case CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_PROBABILITY:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_PROBABILITY:
    schema->type = CUDNN_TYPE_FLOAT;
    break;
  case CUDNN_ATTR_MATMUL_PADDING_VALUE:
    schema->type = CUDNN_TYPE_DOUBLE;
    break;
  case CUDNN_ATTR_CONVOLUTION_CONV_MODE:
    schema->type = CUDNN_TYPE_CONVOLUTION_MODE;
    break;
  case CUDNN_ATTR_ENGINEHEUR_MODE:
    schema->type = CUDNN_TYPE_HEUR_MODE;
    break;
  case CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH:
  case CUDNN_ATTR_ENGINEHEUR_RESULTS:
  case CUDNN_ATTR_ENGINEHEUR_DEVICEPROP:
  case CUDNN_ATTR_KERNEL_CACHE_OPERATION_GRAPH:
  case CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED:
  case CUDNN_ATTR_ENGINECFG_ENGINE:
  case CUDNN_ATTR_ENGINECFG_KNOB_CHOICES:
  case CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG:
  case CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE:
  case CUDNN_ATTR_INTERMEDIATE_INFO_DEPENDENT_ATTRIBUTES:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY:
  case CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR:
  case CUDNN_ATTR_OPERATION_POINTWISE_XDESC:
  case CUDNN_ATTR_OPERATION_POINTWISE_BDESC:
  case CUDNN_ATTR_OPERATION_POINTWISE_YDESC:
  case CUDNN_ATTR_OPERATION_POINTWISE_DXDESC:
  case CUDNN_ATTR_OPERATION_POINTWISE_DYDESC:
  case CUDNN_ATTR_OPERATION_POINTWISE_TDESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_FWD_IDXDESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_IDXDESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC:
  case CUDNN_ATTR_OPERATIONGRAPH_OPS:
  case CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC:
  case CUDNN_ATTR_ENGINE_OPERATION_GRAPH:
  case CUDNN_ATTR_ENGINE_KNOB_INFO:
  case CUDNN_ATTR_ENGINE_LAYOUT_INFO:
  case CUDNN_ATTR_OPERATION_NORM_FWD_XDESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_EXP_AVG_FACTOR_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_MEAN_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_VAR_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_MEAN_DESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_VAR_DESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_XDESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_MEAN_DESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_INV_VARIANCE_DESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_EPSILON_DESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC:
  case CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC:
  case CUDNN_ATTR_OPERATION_NORM_FWD_YDESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_STATSDESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH:
  case CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC:
  case CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_KVDESC:
  case CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_QDESC:
  case CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_LEFT_BOUND_DESC:
  case CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SHIFT_RIGHT_BOUND_DESC:
  case CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC:
  case CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_QDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_KDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_VDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_ODESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_STATSDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_SCALEDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_QDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_KVDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DQDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DKDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DVDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DODDESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_SINK_DESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DSINK_DESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_DESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_SEED_DESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_OFFSET_DESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_RNG_DUMP_DESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SEED_DESC:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_OFFSET_DESC:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_SOFTMAX_DESC:
  case CUDNN_ATTR_OPERATION_SOFTMAX_XDESC:
  case CUDNN_ATTR_OPERATION_SOFTMAX_YDESC:
  case CUDNN_ATTR_OPERATION_SOFTMAX_STATS_DESC:
  case CUDNN_ATTR_OPERATION_SOFTMAX_MAX_DESC:
  case CUDNN_ATTR_OPERATION_SOFTMAX_SUM_EXP_DESC:
  case CUDNN_ATTR_OPERATION_SOFTMAX_SINK_DESC:
  case CUDNN_ATTR_OPERATION_REDUCTION_XDESC:
  case CUDNN_ATTR_OPERATION_REDUCTION_YDESC:
  case CUDNN_ATTR_OPERATION_REDUCTION_DESC:
  case CUDNN_ATTR_OPERATION_RNG_YDESC:
  case CUDNN_ATTR_OPERATION_RNG_SEED:
  case CUDNN_ATTR_OPERATION_RNG_DESC:
  case CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC:
  case CUDNN_ATTR_OPERATION_RESHAPE_XDESC:
  case CUDNN_ATTR_OPERATION_RESHAPE_YDESC:
  case CUDNN_ATTR_OPERATION_MATMUL_ADESC:
  case CUDNN_ATTR_OPERATION_MATMUL_BDESC:
  case CUDNN_ATTR_OPERATION_MATMUL_CDESC:
  case CUDNN_ATTR_OPERATION_MATMUL_DESC:
  case CUDNN_ATTR_OPERATION_MATMUL_GEMM_M_OVERRIDE_DESC:
  case CUDNN_ATTR_OPERATION_MATMUL_GEMM_N_OVERRIDE_DESC:
  case CUDNN_ATTR_OPERATION_MATMUL_GEMM_K_OVERRIDE_DESC:
    schema->type = CUDNN_TYPE_BACKEND_DESCRIPTOR;
    break;
  case CUDNN_ATTR_EXECUTION_PLAN_HANDLE:
  case CUDNN_ATTR_OPERATIONGRAPH_HANDLE:
    schema->type = CUDNN_TYPE_HANDLE;
    break;
  case CUDNN_ATTR_EXECUTION_PLAN_CUDA_GRAPH_RETENTION:
    schema->type = CUDNN_TYPE_CUDA_GRAPH_RETENTION;
    break;
  case CUDNN_ATTR_TENSOR_DIMENSIONS:
  case CUDNN_ATTR_TENSOR_STRIDES:
    schema->type = CUDNN_TYPE_INT64;
    schema->minimum_count = 1;
    schema->maximum_count = NVK_CUDNN_MAX_TENSOR_RANK;
    break;
  case CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT:
  case CUDNN_ATTR_TENSOR_VECTOR_COUNT:
  case CUDNN_ATTR_TENSOR_VECTORIZED_DIMENSION:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_INPUT_UID:
  case CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_OUTPUT_UID:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_INPUT_UID:
  case CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_OUTPUT_UID:
  case CUDNN_ATTR_TENSOR_UNIQUE_ID:
  case CUDNN_ATTR_CONVOLUTION_DILATIONS:
  case CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES:
  case CUDNN_ATTR_CONVOLUTION_POST_PADDINGS:
  case CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS:
  case CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS:
  case CUDNN_ATTR_POINTWISE_AXIS:
  case CUDNN_ATTR_INTERMEDIATE_INFO_UNIQUE_ID:
  case CUDNN_ATTR_INTERMEDIATE_INFO_SIZE:
  case CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE:
  case CUDNN_ATTR_ENGINE_GLOBAL_INDEX:
  case CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE:
  case CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE:
  case CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT:
  case CUDNN_ATTR_KERNEL_CACHE_REVISION:
  case CUDNN_ATTR_KERNEL_CACHE_ENTRY_COUNT:
  case CUDNN_ATTR_TENSOR_RAGGED_OFFSET_MULTIPLIER:
    schema->type = CUDNN_TYPE_INT64;
    break;
  case CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED:
  case CUDNN_ATTR_ENGINEHEUR_SM_COUNT_TARGET:
    schema->type = CUDNN_TYPE_INT32;
    break;
  case CUDNN_ATTR_ENGINE_SM_COUNT_TARGET:
    schema->type = CUDNN_TYPE_INT32;
    break;
  case CUDNN_ATTR_ENGINE_SHARED_MEMORY_LIMIT:
    schema->type = CUDNN_TYPE_INT64;
    break;
  case CUDNN_ATTR_ENGINE_NUMERICAL_NOTE:
    schema->type = CUDNN_TYPE_NUMERICAL_NOTE;
    schema->minimum_count = 0;
    schema->maximum_count = INT64_MAX;
    schema->writable = false;
    break;
  case CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE:
    schema->type = CUDNN_TYPE_BEHAVIOR_NOTE;
    schema->minimum_count = 0;
    schema->maximum_count = INT64_MAX;
    schema->writable = false;
    break;
  case CUDNN_ATTR_ENGINEHEUR_SHARED_MEMORY_LIMIT:
    schema->type = CUDNN_TYPE_INT32;
    break;
  case CUDNN_ATTR_TENSOR_IS_VIRTUAL:
  case CUDNN_ATTR_OPERATION_SOFTMAX_STATS_LOG2:
  case CUDNN_ATTR_TENSOR_IS_BY_VALUE:
  case CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED:
  case CUDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED:
  case CUDNN_ATTR_REDUCTION_IS_DETERMINISTIC:
    schema->type = CUDNN_TYPE_BOOLEAN;
    break;
  case CUDNN_ATTR_TENSOR_REORDERING_MODE:
    schema->type = CUDNN_TYPE_TENSOR_REORDERING_MODE;
    break;
  case CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE:
  case CUDNN_ATTR_KNOB_INFO_TYPE:
    schema->type = CUDNN_TYPE_KNOB_TYPE;
    break;
  case CUDNN_ATTR_KNOB_INFO_MAXIMUM_VALUE:
  case CUDNN_ATTR_KNOB_INFO_MINIMUM_VALUE:
  case CUDNN_ATTR_KNOB_INFO_STRIDE:
    schema->type = CUDNN_TYPE_INT64;
    break;
  case CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION:
  case CUDNN_ATTR_DEVICEPROP_JSON_REPRESENTATION:
    schema->type = CUDNN_TYPE_CHAR;
    schema->minimum_count = 0;
    schema->maximum_count = INT64_MAX;
    break;
  case CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION:
    schema->type = CUDNN_TYPE_CHAR;
    schema->maximum_count = 512;
    break;
  case CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS:
  case CUDNN_ATTR_VARIANT_PACK_OVERRIDE_UNIQUE_IDS:
    schema->type = CUDNN_TYPE_INT64;
    schema->minimum_count = 0;
    schema->maximum_count = INT64_MAX;
    break;
  case CUDNN_ATTR_VARIANT_PACK_OVERRIDE_SHAPES:
  case CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES:
    schema->type = CUDNN_TYPE_VOID_PTR;
    break;
  case CUDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS:
  case CUDNN_ATTR_EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS:
    schema->type = CUDNN_TYPE_INT64;
    schema->minimum_count = 0;
    schema->maximum_count = INT64_MAX;
    schema->writable = false;
    break;
  case CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS:
  case CUDNN_ATTR_VARIANT_PACK_INTERMEDIATES:
  case CUDNN_ATTR_TENSOR_CONSTANT_VALUE:
    schema->type = CUDNN_TYPE_VOID_PTR;
    schema->minimum_count = name == CUDNN_ATTR_TENSOR_CONSTANT_VALUE ? 1 : 0;
    schema->maximum_count = name == CUDNN_ATTR_TENSOR_CONSTANT_VALUE
                                ? 1
                                : INT64_MAX;
    break;
  case CUDNN_ATTR_VARIANT_PACK_WORKSPACE:
    schema->type = CUDNN_TYPE_VOID_PTR;
    break;
  default:
    return false;
  }

  if (schema->type == CUDNN_TYPE_INT64 &&
      (name == CUDNN_ATTR_CONVOLUTION_DILATIONS ||
       name == CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES ||
       name == CUDNN_ATTR_CONVOLUTION_POST_PADDINGS ||
       name == CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS)) {
    schema->minimum_count = 1;
    schema->maximum_count = NVK_CUDNN_MAX_SPATIAL_RANK;
  }
  if (schema->type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
    schema->minimum_count = 1;
    schema->maximum_count = 1;
    if (name == CUDNN_ATTR_ENGINEHEUR_RESULTS ||
        name == CUDNN_ATTR_ENGINECFG_KNOB_CHOICES ||
        name == CUDNN_ATTR_OPERATIONGRAPH_OPS ||
        name == CUDNN_ATTR_ENGINE_KNOB_INFO ||
        name == CUDNN_ATTR_ENGINE_LAYOUT_INFO ||
        name == CUDNN_ATTR_INTERMEDIATE_INFO_DEPENDENT_ATTRIBUTES) {
      schema->minimum_count = 0;
      schema->maximum_count = INT64_MAX;
    }
  }
  if (name == CUDNN_ATTR_ENGINEHEUR_RESULTS ||
      name == CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED ||
      name == CUDNN_ATTR_KERNEL_CACHE_REVISION ||
      name == CUDNN_ATTR_KERNEL_CACHE_ENTRY_COUNT ||
      name == CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE ||
      name == CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED ||
      name == CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE ||
      name == CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT ||
      name == CUDNN_ATTR_ENGINECFG_INTERMEDIATE_INFO)
    schema->writable = false;
  return true;
}

static size_t attribute_type_size(cudnnBackendAttributeType_t type)
{
  switch (type) {
  case CUDNN_TYPE_HANDLE:
    return sizeof(cudnnHandle_t);
  case CUDNN_TYPE_DATA_TYPE:
    return sizeof(cudnnDataType_t);
  case CUDNN_TYPE_BOOLEAN:
    return sizeof(bool);
  case CUDNN_TYPE_INT64:
    return sizeof(int64_t);
  case CUDNN_TYPE_FLOAT:
    return sizeof(float);
  case CUDNN_TYPE_DOUBLE:
    return sizeof(double);
  case CUDNN_TYPE_VOID_PTR:
    return sizeof(void *);
  case CUDNN_TYPE_FRACTION:
    return sizeof(cudnnFraction_t);
  case CUDNN_TYPE_RESAMPLE_MODE:
    return sizeof(cudnnResampleMode_t);
  case CUDNN_TYPE_PADDING_MODE:
    return sizeof(cudnnPaddingMode_t);
  case CUDNN_TYPE_CONVOLUTION_MODE:
    return sizeof(cudnnConvolutionMode_t);
  case CUDNN_TYPE_HEUR_MODE:
    return sizeof(cudnnBackendHeurMode_t);
  case CUDNN_TYPE_NAN_PROPOGATION:
    return sizeof(cudnnNanPropagation_t);
  case CUDNN_TYPE_NORM_MODE:
    return sizeof(cudnnBackendNormMode_t);
  case CUDNN_TYPE_NORM_FWD_PHASE:
    return sizeof(cudnnBackendNormFwdPhase_t);
  case CUDNN_TYPE_POINTWISE_MODE:
    return sizeof(cudnnPointwiseMode_t);
  case CUDNN_TYPE_RNG_DISTRIBUTION:
    return sizeof(cudnnRngDistribution_t);
  case CUDNN_TYPE_REDUCTION_OPERATOR_TYPE:
    return sizeof(cudnnReduceTensorOp_t);
  case CUDNN_TYPE_RESHAPE_MODE:
    return sizeof(cudnnBackendReshapeMode_t);
  case CUDNN_TYPE_BACKEND_DESCRIPTOR:
    return sizeof(cudnnBackendDescriptor_t);
  case CUDNN_TYPE_INT32:
    return sizeof(int32_t);
  case CUDNN_TYPE_CHAR:
    return sizeof(char);
  case CUDNN_TYPE_TENSOR_REORDERING_MODE:
  case CUDNN_TYPE_KNOB_TYPE:
    return sizeof(int32_t);
  case CUDNN_TYPE_NUMERICAL_NOTE:
    return sizeof(cudnnBackendNumericalNote_t);
  case CUDNN_TYPE_BEHAVIOR_NOTE:
    return sizeof(cudnnBackendBehaviorNote_t);
  case CUDNN_TYPE_CUDA_GRAPH_RETENTION:
    return sizeof(cudnnCudaGraphRetention_t);
  default:
    return 0;
  }
}

static bool attribute_accepts_double(cudnnBackendAttributeName_t name)
{
  switch (name) {
  case CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP:
  case CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP:
  case CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE:
  case CUDNN_ATTR_POINTWISE_ELU_ALPHA:
  case CUDNN_ATTR_POINTWISE_SOFTPLUS_BETA:
  case CUDNN_ATTR_POINTWISE_SWISH_BETA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA:
  case CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA:
  case CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA:
  case CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA:
  case CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA:
  case CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1:
  case CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2:
    return true;
  default:
    return false;
  }
}

static cudnnStatus_t capture_context(CUcontext *context_out)
{
  if (!context_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *context_out = NULL;
  CUcontext current = NULL;
  CUresult result = cuCtxGetCurrent(&current);
  if (result == CUDA_SUCCESS) {
    *context_out = current;
    return CUDNN_STATUS_SUCCESS;
  }
  if (result == CUDA_ERROR_NOT_INITIALIZED ||
      result == CUDA_ERROR_DEINITIALIZED || result == CUDA_ERROR_INVALID_CONTEXT)
    return CUDNN_STATUS_SUCCESS;
  if (result == CUDA_ERROR_NOT_SUPPORTED)
    return CUDNN_STATUS_NOT_SUPPORTED;
  return CUDNN_STATUS_NOT_INITIALIZED;
}

static cudnnStatus_t validate_context(struct cudnnBackendDescriptorStruct *entry)
{
  if (!entry)
    return CUDNN_STATUS_BAD_PARAM;
  CUcontext current = NULL;
  CUresult result = cuCtxGetCurrent(&current);
  if (result == CUDA_ERROR_NOT_INITIALIZED ||
      result == CUDA_ERROR_DEINITIALIZED || result == CUDA_ERROR_INVALID_CONTEXT)
    return entry->context ? CUDNN_STATUS_NOT_INITIALIZED
                          : CUDNN_STATUS_SUCCESS;
  if (result == CUDA_ERROR_NOT_SUPPORTED)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS)
    return CUDNN_STATUS_NOT_INITIALIZED;
  if (!entry->context) {
    entry->context = current;
    return CUDNN_STATUS_SUCCESS;
  }
  if (!current)
    return CUDNN_STATUS_NOT_INITIALIZED;
  return current == entry->context ? CUDNN_STATUS_SUCCESS
                                   : CUDNN_STATUS_BAD_PARAM;
}

cudnnStatus_t nvk_cudnn_backend_lookup(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendDescriptorType_t expected_type, bool require_finalized,
    struct cudnnBackendDescriptorStruct **entry_out)
{
  if (!descriptor || !entry_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *entry_out = NULL;
  pthread_mutex_lock(&g_backend_registry_lock);
  struct cudnnBackendDescriptorStruct *entry =
      find_descriptor_unlocked(descriptor);
  if (!entry || entry->magic != NVK_CUDNN_BACKEND_MAGIC ||
      entry->destroy_pending || entry->destroying) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (!pthread_equal(entry->owner, pthread_self()) &&
      !(entry->type == CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR && entry->finalized)) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (expected_type != (cudnnBackendDescriptorType_t)-1 &&
      entry->type != expected_type) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE;
  }
  if (require_finalized && !entry->finalized) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
  }
  pthread_mutex_unlock(&g_backend_registry_lock);
  cudnnStatus_t status = validate_context(entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *entry_out = entry;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_backend_lookup_for_release(
    cudnnBackendDescriptor_t descriptor,
    struct cudnnBackendDescriptorStruct **entry_out)
{
  if (!descriptor || !entry_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *entry_out = NULL;
  pthread_mutex_lock(&g_backend_registry_lock);
  struct cudnnBackendDescriptorStruct *entry =
      find_descriptor_unlocked(descriptor);
  if (!entry || entry->magic != NVK_CUDNN_BACKEND_MAGIC ||
      !entry->destroying ||
      entry->dependent_count ||
      (!entry->client_released && !entry->auto_destroy_when_unreferenced)) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  *entry_out = entry;
  pthread_mutex_unlock(&g_backend_registry_lock);
  return CUDNN_STATUS_SUCCESS;
}

static nvk_cudnn_backend_attribute *find_attribute(
    struct cudnnBackendDescriptorStruct *entry,
    cudnnBackendAttributeName_t name)
{
  if (!entry)
    return NULL;
  for (size_t index = 0; index < entry->attribute_count; ++index) {
    if (entry->attributes[index].name == name)
      return &entry->attributes[index];
  }
  return NULL;
}

static bool tensor_descriptor_is_scalar(
    struct cudnnBackendDescriptorStruct *entry)
{
  if (!entry || entry->type != CUDNN_BACKEND_TENSOR_DESCRIPTOR)
    return false;
  nvk_cudnn_backend_attribute *dimensions =
      find_attribute(entry, CUDNN_ATTR_TENSOR_DIMENSIONS);
  nvk_cudnn_backend_attribute *strides =
      find_attribute(entry, CUDNN_ATTR_TENSOR_STRIDES);
  if (!dimensions || !strides || dimensions->type != CUDNN_TYPE_INT64 ||
      strides->type != CUDNN_TYPE_INT64 || dimensions->count < 1 ||
      dimensions->count != strides->count)
    return false;
  const int64_t *dimension_values = dimensions->values;
  // Some Frontend graphs preserve the layout of an allocation with padding.
  // Singleton axes still address just the first element at the supplied base.
  for (int64_t index = 0; index < dimensions->count; ++index)
    if (dimension_values[index] != 1)
      return false;
  return true;
}

cudnnStatus_t nvk_cudnn_backend_get_attribute_data(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attribute_name,
    cudnnBackendAttributeType_t attribute_type, const void **values_out,
    int64_t *count_out)
{
  if (!values_out || !count_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *values_out = NULL;
  *count_out = 0;
  struct cudnnBackendDescriptorStruct *entry = NULL;
  cudnnStatus_t status = nvk_cudnn_backend_lookup(
      descriptor, (cudnnBackendDescriptorType_t)-1, false, &entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  nvk_cudnn_backend_attribute *attribute = find_attribute(entry, attribute_name);
  if (!attribute)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (attribute->type != attribute_type)
    return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
  /* Frontend supplies these as opaque C++ vector objects. cuDNN 9.28.1's
   * documented Backend getter ABI does not define a readable representation. */
  if (attribute_name == CUDNN_ATTR_VARIANT_PACK_OVERRIDE_SHAPES ||
      attribute_name == CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES)
    return CUDNN_STATUS_NOT_SUPPORTED;
  *values_out = attribute->values;
  *count_out = attribute->count;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_backend_get_shape_overrides(
    cudnnBackendDescriptor_t pack, nvk_cudnn_shape_overrides *out)
{
  if (!out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(out, 0, sizeof(*out));

  struct cudnnBackendDescriptorStruct *entry = NULL;
  cudnnStatus_t status = nvk_cudnn_backend_lookup(
      pack, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, true, &entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const nvk_cudnn_backend_attribute *uids = find_attribute(
      entry, CUDNN_ATTR_VARIANT_PACK_OVERRIDE_UNIQUE_IDS);
  const nvk_cudnn_backend_attribute *shape_attr = find_attribute(
      entry, CUDNN_ATTR_VARIANT_PACK_OVERRIDE_SHAPES);
  const nvk_cudnn_backend_attribute *stride_attr = find_attribute(
      entry, CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES);
  if (!uids && !shape_attr && !stride_attr)
    return CUDNN_STATUS_SUCCESS;
  if (!uids || !shape_attr || !stride_attr)
    return CUDNN_STATUS_BAD_PARAM;
  if (uids->type != CUDNN_TYPE_INT64)
    return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
  if (shape_attr->type != CUDNN_TYPE_VOID_PTR ||
      stride_attr->type != CUDNN_TYPE_VOID_PTR)
    return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
  if (uids->count < 0 || (uids->count > 0 && !uids->values) ||
      shape_attr->count != 1 || stride_attr->count != 1 ||
      !shape_attr->values || !stride_attr->values)
    return CUDNN_STATUS_BAD_PARAM;

  const nvk_cudnn_shape_override_storage *shapes = shape_attr->values;
  const nvk_cudnn_shape_override_storage *strides = stride_attr->values;
  if (shapes->count != (size_t)uids->count ||
      strides->count != (size_t)uids->count)
    return CUDNN_STATUS_BAD_PARAM;

  out->count = (size_t)uids->count;
  out->uids = uids->values;
  out->shapes = out->count ? nvk_cudnn_shape_override_rows_const(shapes) : NULL;
  out->strides = out->count ? nvk_cudnn_shape_override_rows_const(strides) : NULL;
  return CUDNN_STATUS_SUCCESS;
}

static bool reaches_descriptor_unlocked(
    struct cudnnBackendDescriptorStruct *start,
    struct cudnnBackendDescriptorStruct *target)
{
  if (!start || !target)
    return false;
  size_t capacity = g_backend_descriptor_count + 1u;
  struct cudnnBackendDescriptorStruct **stack =
      calloc(capacity, sizeof(*stack));
  struct cudnnBackendDescriptorStruct **visited =
      calloc(capacity, sizeof(*visited));
  if (!stack || !visited) {
    free(stack);
    free(visited);
    return true; /* Reject on allocation failure rather than risk a cycle. */
  }
  size_t stack_count = 1u;
  size_t visited_count = 0u;
  stack[0] = start;
  bool found = false;
  while (stack_count && !found) {
    struct cudnnBackendDescriptorStruct *current = stack[--stack_count];
    if (current == target) {
      found = true;
      break;
    }
    bool seen = false;
    for (size_t i = 0; i < visited_count; ++i) {
      if (visited[i] == current) {
        seen = true;
        break;
      }
    }
    if (seen)
      continue;
    if (visited_count >= capacity) {
      found = true;
      break;
    }
    visited[visited_count++] = current;
    for (size_t i = 0; i < current->attribute_count; ++i) {
      const nvk_cudnn_backend_attribute *attr = &current->attributes[i];
      if (attr->type != CUDNN_TYPE_BACKEND_DESCRIPTOR || !attr->values)
        continue;
      cudnnBackendDescriptor_t *children = attr->values;
      for (int64_t j = 0; j < attr->count; ++j) {
        struct cudnnBackendDescriptorStruct *child =
            find_descriptor_unlocked(children[j]);
        if (child && stack_count < capacity)
          stack[stack_count++] = child;
        else if (child)
          found = true;
      }
    }
  }
  free(stack);
  free(visited);
  return found;
}

static cudnnStatus_t destroy_claimed_entry(
    struct cudnnBackendDescriptorStruct *entry);
static void mark_destroy_pending(
    struct cudnnBackendDescriptorStruct *entry);

static void release_child_references(
    const nvk_cudnn_backend_attribute *attribute)
{
  if (!attribute || attribute->type != CUDNN_TYPE_BACKEND_DESCRIPTOR ||
      !attribute->values)
    return;
  cudnnBackendDescriptor_t *children = attribute->values;
  for (int64_t i = 0; i < attribute->count; ++i) {
    struct cudnnBackendDescriptorStruct *claimed = NULL;
    pthread_mutex_lock(&g_backend_registry_lock);
    struct cudnnBackendDescriptorStruct *child =
        find_descriptor_unlocked(children[i]);
    if (child && child->dependent_count) {
      --child->dependent_count;
      if (!child->dependent_count && !child->destroying &&
          (child->client_released || child->auto_destroy_when_unreferenced)) {
        if (nvk_cudnn_api_lock_active_count() != 0) {
          child->destroy_pending = true;
        } else {
          child->destroy_pending = false;
          child->destroying = true;
          claimed = child;
        }
      }
    }
    pthread_mutex_unlock(&g_backend_registry_lock);
    if (claimed) {
      cudnnStatus_t status = destroy_claimed_entry(claimed);
      if (status != CUDNN_STATUS_SUCCESS)
        mark_destroy_pending(claimed);
    }
  }
}

static cudnnStatus_t set_attribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attribute_name,
    cudnnBackendAttributeType_t attribute_type, int64_t element_count,
    const void *array_of_elements, bool internal)
{
  if (element_count < 0)
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
  if (element_count > 0 && !array_of_elements)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  struct cudnnBackendDescriptorStruct *entry = NULL;
  cudnnStatus_t status = nvk_cudnn_backend_lookup(
      descriptor, (cudnnBackendDescriptorType_t)-1, false, &entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (entry->client_released)
    return CUDNN_STATUS_BAD_PARAM;
  if (entry->finalized)
    return CUDNN_STATUS_BAD_PARAM;

  nvk_cudnn_attribute_schema schema;
  if (!get_attribute_schema(attribute_name, &schema) ||
      !descriptor_has_attribute(entry->type, attribute_name))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (schema.type != attribute_type &&
      !(schema.type == CUDNN_TYPE_FRACTION && attribute_type == CUDNN_TYPE_INT64) &&
      !(attribute_name == CUDNN_ATTR_OPERATION_RNG_SEED &&
        attribute_type == CUDNN_TYPE_INT64) &&
      !(attribute_type == CUDNN_TYPE_DOUBLE &&
        attribute_accepts_double(attribute_name)))
    return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
  if (!internal && !schema.writable)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (element_count < schema.minimum_count ||
      element_count > schema.maximum_count)
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
  size_t element_size = attribute_type_size(attribute_type);
  if (!element_size || (uint64_t)element_count > SIZE_MAX / element_size)
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
  size_t byte_count = (size_t)element_count * element_size;
  void *new_values = NULL;
  if (attribute_name == CUDNN_ATTR_VARIANT_PACK_OVERRIDE_SHAPES ||
      attribute_name == CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES) {
    size_t row_count = 0;
    status = nvk_cudnn_snapshot_shape_rows(array_of_elements, &new_values,
                                            &row_count);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    const nvk_cudnn_shape_override_storage *snapshot = new_values;
    if (!snapshot || snapshot->count != row_count) {
      free(new_values);
      return CUDNN_STATUS_INTERNAL_ERROR;
    }
  } else if (byte_count) {
    new_values = malloc(byte_count);
    if (!new_values)
      return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
    memcpy(new_values, array_of_elements, byte_count);
  }

  CUcontext new_context = entry->context;
  if (attribute_type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
    cudnnBackendDescriptor_t *children = new_values;
    pthread_mutex_lock(&g_backend_registry_lock);
    bool invalid = false;
    for (int64_t i = 0; i < element_count; ++i) {
      struct cudnnBackendDescriptorStruct *child =
          find_descriptor_unlocked(children[i]);
      /* A returned engine can share the graph kept alive by its source
       * engine config, even after the caller has released the graph handle. */
      if (!children[i] || !child || child->magic != NVK_CUDNN_BACKEND_MAGIC ||
          (child->client_released && (!internal || !child->dependent_count)) ||
          (!pthread_equal(child->owner, entry->owner) &&
           !(child->type == CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR && child->finalized)) ||
          (child->context && new_context && child->context != new_context) ||
          child == entry || reaches_descriptor_unlocked(child, entry)) {
        invalid = true;
        break;
      }
      if (child->context)
        new_context = child->context;
    }
    if (invalid) {
      pthread_mutex_unlock(&g_backend_registry_lock);
      free(new_values);
      return CUDNN_STATUS_BAD_PARAM;
    }
    for (int64_t i = 0; i < element_count; ++i) {
      struct cudnnBackendDescriptorStruct *child =
          find_descriptor_unlocked(children[i]);
      if (child)
        ++child->dependent_count;
    }
    pthread_mutex_unlock(&g_backend_registry_lock);
  }

  nvk_cudnn_backend_attribute *old_attribute =
      find_attribute(entry, attribute_name);
  nvk_cudnn_backend_attribute old_value = {0};
  if (old_attribute) {
    old_value = *old_attribute;
    old_attribute->type = attribute_type;
    old_attribute->count = element_count;
    old_attribute->values = new_values;
  } else {
    if (entry->attribute_count == SIZE_MAX / sizeof(*entry->attributes)) {
      nvk_cudnn_backend_attribute temporary = {attribute_name, attribute_type,
                                                element_count, new_values};
      release_child_references(&temporary);
      free(new_values);
      return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
    }
    nvk_cudnn_backend_attribute *expanded = realloc(
        entry->attributes,
        (entry->attribute_count + 1u) * sizeof(*entry->attributes));
    if (!expanded) {
      nvk_cudnn_backend_attribute temporary = {attribute_name, attribute_type,
                                                element_count, new_values};
      release_child_references(&temporary);
      free(new_values);
      return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
    }
    entry->attributes = expanded;
    entry->attributes[entry->attribute_count++] =
        (nvk_cudnn_backend_attribute){attribute_name, attribute_type,
                                      element_count, new_values};
  }
  if (old_attribute)
    release_child_references(&old_value);
  free(old_value.values);
  if (new_context)
    entry->context = new_context;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_backend_set_internal(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attribute_name,
    cudnnBackendAttributeType_t attribute_type, int64_t element_count,
    const void *array_of_elements)
{
  return set_attribute(descriptor, attribute_name, attribute_type,
                       element_count, array_of_elements, true);
}

static cudnnStatus_t create_descriptor(
    cudnnBackendDescriptorType_t descriptor_type,
    cudnnBackendDescriptor_t *descriptor_out, bool auto_destroy);

cudnnStatus_t nvk_cudnn_backend_create_internal(
    cudnnBackendDescriptorType_t descriptor_type,
    cudnnBackendDescriptor_t *descriptor_out)
{
  return create_descriptor(descriptor_type, descriptor_out, false);
}

cudnnStatus_t nvk_cudnn_backend_create_owned_internal(
    cudnnBackendDescriptorType_t descriptor_type,
    cudnnBackendDescriptor_t *descriptor_out)
{
  return create_descriptor(descriptor_type, descriptor_out, true);
}

static cudnnStatus_t create_descriptor(
    cudnnBackendDescriptorType_t descriptor_type,
    cudnnBackendDescriptor_t *descriptor_out, bool auto_destroy)
{
  if (!descriptor_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *descriptor_out = NULL;
  if (!descriptor_type_is_valid(descriptor_type))
    return CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE;
  struct cudnnBackendDescriptorStruct *entry = calloc(1, sizeof(*entry));
  if (!entry)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  entry->magic = NVK_CUDNN_BACKEND_MAGIC;
  entry->type = descriptor_type;
  entry->owner = pthread_self();
  entry->auto_destroy_when_unreferenced = auto_destroy;
  cudnnStatus_t status = capture_context(&entry->context);
  if (status != CUDNN_STATUS_SUCCESS) {
    free(entry);
    return status;
  }
  pthread_mutex_lock(&g_backend_registry_lock);
  entry->next = g_backend_descriptors;
  g_backend_descriptors = entry;
  ++g_backend_descriptor_count;
  pthread_mutex_unlock(&g_backend_registry_lock);
  *descriptor_out = (cudnnBackendDescriptor_t)entry;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_backend_mark_finalized(
    cudnnBackendDescriptor_t descriptor)
{
  struct cudnnBackendDescriptorStruct *entry = NULL;
  cudnnStatus_t status = nvk_cudnn_backend_lookup(
      descriptor, (cudnnBackendDescriptorType_t)-1, false, &entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (entry->finalized)
    return CUDNN_STATUS_SUCCESS;
  status = validate_context(entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  entry->finalized = true;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_child_attributes(
    struct cudnnBackendDescriptorStruct *entry)
{
  for (size_t i = 0; i < entry->attribute_count; ++i) {
    const nvk_cudnn_backend_attribute *attribute = &entry->attributes[i];
    if (attribute->type != CUDNN_TYPE_BACKEND_DESCRIPTOR)
      continue;
    const cudnnBackendDescriptor_t *children = attribute->values;
    for (int64_t j = 0; j < attribute->count; ++j) {
      struct cudnnBackendDescriptorStruct *child = NULL;
      cudnnStatus_t status = nvk_cudnn_backend_lookup(
          children[j], (cudnnBackendDescriptorType_t)-1, true, &child);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
      if (child->context && entry->context && child->context != entry->context)
        return CUDNN_STATUS_BAD_PARAM;
      if (!entry->context && child->context)
        entry->context = child->context;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_sdpa_dropout(struct cudnnBackendDescriptorStruct *entry,
                                            bool backward)
{
  const nvk_cudnn_backend_attribute *probability = find_attribute(entry, backward
      ? CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_PROBABILITY
      : CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_PROBABILITY);
  const float p = probability ? *(const float *)probability->values : 0.0f;
  if (!(p >= 0.0f && p <= 1.0f) || (backward && p == 1.0f))
    return CUDNN_STATUS_BAD_PARAM;
  const bool seed = find_attribute(entry, backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SEED_DESC
                                                   : CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_SEED_DESC) != NULL;
  const bool offset = find_attribute(entry, backward ? CUDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_OFFSET_DESC
                                                     : CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_OFFSET_DESC) != NULL;
  if (seed != offset || (p > 0.0f && !seed))
    return CUDNN_STATUS_BAD_PARAM;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_variant_pack_shape_overrides(
    struct cudnnBackendDescriptorStruct *entry)
{
  const nvk_cudnn_backend_attribute *base_uids = find_attribute(
      entry, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS);
  const nvk_cudnn_backend_attribute *base_pointers = find_attribute(
      entry, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS);
  const nvk_cudnn_backend_attribute *override_uids = find_attribute(
      entry, CUDNN_ATTR_VARIANT_PACK_OVERRIDE_UNIQUE_IDS);
  const nvk_cudnn_backend_attribute *shape_attr = find_attribute(
      entry, CUDNN_ATTR_VARIANT_PACK_OVERRIDE_SHAPES);
  const nvk_cudnn_backend_attribute *stride_attr = find_attribute(
      entry, CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES);
  const bool has_base_uids = base_uids != NULL;
  const bool has_base_pointers = base_pointers != NULL;
  const bool has_override_uids = override_uids != NULL;
  const bool has_shapes = shape_attr != NULL;
  const bool has_strides = stride_attr != NULL;
  const bool has_any_override =
      has_override_uids || has_shapes || has_strides;
  const bool has_all_overrides =
      has_override_uids && has_shapes && has_strides;

  if (has_base_uids != has_base_pointers ||
      (has_any_override && !has_all_overrides))
    return CUDNN_STATUS_BAD_PARAM;

  /* The official Frontend workspace query finalizes a shape-only variant
   * pack. Ordinary execution packs still need the normal UID/pointer pair. */
  if (!has_base_uids && !has_all_overrides)
    return CUDNN_STATUS_BAD_PARAM;
  if (!has_all_overrides)
    return CUDNN_STATUS_SUCCESS;

  if (override_uids->type != CUDNN_TYPE_INT64)
    return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
  if (shape_attr->type != CUDNN_TYPE_VOID_PTR ||
      stride_attr->type != CUDNN_TYPE_VOID_PTR)
    return CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE;
  if (override_uids->count < 0 ||
      (override_uids->count > 0 && !override_uids->values) ||
      shape_attr->count != 1 || stride_attr->count != 1 ||
      !shape_attr->values || !stride_attr->values)
    return CUDNN_STATUS_BAD_PARAM;

  const nvk_cudnn_shape_override_storage *shapes = shape_attr->values;
  const nvk_cudnn_shape_override_storage *strides = stride_attr->values;
  const size_t override_count = (size_t)override_uids->count;
  if (shapes->count != override_count || strides->count != override_count)
    return CUDNN_STATUS_BAD_PARAM;

  const int64_t *uids = override_uids->values;
  const nvk_cudnn_shape_row *shape_rows =
      nvk_cudnn_shape_override_rows_const(shapes);
  const nvk_cudnn_shape_row *stride_rows =
      nvk_cudnn_shape_override_rows_const(strides);
  for (size_t index = 0; index < override_count; ++index) {
    if (shape_rows[index].rank != stride_rows[index].rank)
      return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    for (size_t prior = 0; prior < index; ++prior) {
      if (uids[prior] == uids[index])
        return CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_required_attributes(
    struct cudnnBackendDescriptorStruct *entry)
{
#define REQUIRE_ATTR(name)                                                     \
  do {                                                                         \
    if (!find_attribute(entry, (name)))                                        \
      return CUDNN_STATUS_BAD_PARAM;                                           \
  } while (0)
  switch (entry->type) {
  case CUDNN_BACKEND_TENSOR_DESCRIPTOR: {
    REQUIRE_ATTR(CUDNN_ATTR_TENSOR_DATA_TYPE);
    REQUIRE_ATTR(CUDNN_ATTR_TENSOR_DIMENSIONS);
    REQUIRE_ATTR(CUDNN_ATTR_TENSOR_STRIDES);
    REQUIRE_ATTR(CUDNN_ATTR_TENSOR_UNIQUE_ID);
    nvk_cudnn_backend_attribute *dims =
        find_attribute(entry, CUDNN_ATTR_TENSOR_DIMENSIONS);
    nvk_cudnn_backend_attribute *strides =
        find_attribute(entry, CUDNN_ATTR_TENSOR_STRIDES);
    if (!dims || !strides || dims->count != strides->count)
      return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    nvk_cudnn_backend_attribute *unique_id =
        find_attribute(entry, CUDNN_ATTR_TENSOR_UNIQUE_ID);
    if (!unique_id || !unique_id->values || unique_id->count != 1)
      return CUDNN_STATUS_BAD_PARAM;
    if (*(const int64_t *)unique_id->values < 0)
      return CUDNN_STATUS_BAD_PARAM;
    const int64_t *dim_values = dims->values;
    const int64_t *stride_values = strides->values;
    for (int64_t i = 0; i < dims->count; ++i) {
      if (dim_values[i] <= 0 || stride_values[i] < 0)
        return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
    }
    break;
  }
  case CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_CONVOLUTION_COMP_TYPE);
    REQUIRE_ATTR(CUDNN_ATTR_CONVOLUTION_CONV_MODE);
    REQUIRE_ATTR(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS);
    REQUIRE_ATTR(CUDNN_ATTR_CONVOLUTION_DILATIONS);
    REQUIRE_ATTR(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES);
    REQUIRE_ATTR(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS);
    REQUIRE_ATTR(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS);
    break;
  case CUDNN_BACKEND_POINTWISE_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_POINTWISE_MODE);
    REQUIRE_ATTR(CUDNN_ATTR_POINTWISE_MATH_PREC);
    break;
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y);
    break;
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY);
    break;
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY);
    break;
  case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_POINTWISE_XDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_POINTWISE_YDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1);
    break;
  case CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR: {
    cudnnStatus_t status = validate_variant_pack_shape_overrides(entry);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    break;
  }
  case CUDNN_BACKEND_MATMUL_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_MATMUL_COMP_TYPE);
    {
      const nvk_cudnn_backend_attribute *compute_type =
          find_attribute(entry, CUDNN_ATTR_MATMUL_COMP_TYPE);
      if (!compute_type || !compute_type->values || compute_type->count != 1)
        return CUDNN_STATUS_BAD_PARAM;
      if (*(const cudnnDataType_t *)compute_type->values != CUDNN_DATA_FLOAT)
        return CUDNN_STATUS_NOT_SUPPORTED;

      const nvk_cudnn_backend_attribute *padding =
          find_attribute(entry, CUDNN_ATTR_MATMUL_PADDING_VALUE);
      if (padding) {
        if (padding->type != CUDNN_TYPE_DOUBLE || !padding->values ||
            padding->count != 1)
          return CUDNN_STATUS_BAD_PARAM;
        if (*(const double *)padding->values != 0.0)
          return CUDNN_STATUS_NOT_SUPPORTED;
      }
    }
    break;
  case CUDNN_BACKEND_RESAMPLE_DESCRIPTOR: {
    REQUIRE_ATTR(CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS);
    const int64_t rank = *(const int64_t *)find_attribute(
        entry, CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS)->values;
    if (rank <= 0 || rank > NVK_CUDNN_MAX_SPATIAL_RANK)
      return CUDNN_STATUS_BAD_PARAM;
    for (int name = CUDNN_ATTR_RESAMPLE_POST_PADDINGS;
         name <= CUDNN_ATTR_RESAMPLE_WINDOW_DIMS; ++name) {
      const nvk_cudnn_backend_attribute *attr =
          find_attribute(entry, (cudnnBackendAttributeName_t)name);
      if (!attr || attr->count != rank)
        return CUDNN_STATUS_BAD_PARAM;
      if (attr->type == CUDNN_TYPE_FRACTION) {
        const cudnnFraction_t *values = attr->values;
        for (int64_t i = 0; i < rank; ++i)
          if (values[i].denominator == 0)
            return CUDNN_STATUS_BAD_PARAM;
      }
    }
    break;
  }
  case CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC);
    break;
  case CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC);
    break;
  case CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR: {
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC);
    const bool seq_q = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC) != NULL;
    const bool seq_kv = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC) != NULL;
    const bool subgraph = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH) != NULL;
    const bool input_uid = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_INPUT_UID) != NULL;
    const bool output_uid = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_OUTPUT_UID) != NULL;
    if (seq_q != seq_kv || subgraph != input_uid || subgraph != output_uid ||
        (find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_FWD_STATSDESC) &&
         find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_FWD_SOFTMAX_DESC)))
      return CUDNN_STATUS_BAD_PARAM;
    return validate_sdpa_dropout(entry, false);
  }
  case CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR: {
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_QDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_KDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_VDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_ODESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_STATSDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_DQDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_DKDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_DVDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SDPA_BWD_DODDESC);
    const bool seq_q = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_QDESC) != NULL;
    const bool seq_kv = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_KVDESC) != NULL;
    const bool subgraph = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH) != NULL;
    const bool input_uid = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_INPUT_UID) != NULL;
    const bool output_uid = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_OUTPUT_UID) != NULL;
    const bool dbias = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_DESC) != NULL;
    const bool sink = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_BWD_SINK_DESC) != NULL;
    const bool dsink = find_attribute(entry, CUDNN_ATTR_OPERATION_SDPA_BWD_DSINK_DESC) != NULL;
    if (seq_q != seq_kv || subgraph != input_uid || subgraph != output_uid ||
        (dbias && !subgraph) || (dsink && !sink))
      return CUDNN_STATUS_BAD_PARAM;
    return validate_sdpa_dropout(entry, true);
  }
  case CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR: {
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE);
    const cudnnPointwiseMode_t mode = *(const cudnnPointwiseMode_t *)find_attribute(
        entry, CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE)->values;
    const bool left = find_attribute(entry, CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_LEFT_BOUND_DESC) != NULL;
    const bool shift = find_attribute(entry, CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SHIFT_RIGHT_BOUND_DESC) != NULL;
    const bool seq_q = find_attribute(entry, CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_QDESC) != NULL;
    const bool seq_kv = find_attribute(entry, CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_KVDESC) != NULL;
    if (mode != CUDNN_POINTWISE_CMP_GT && mode != CUDNN_POINTWISE_CMP_GE)
      return CUDNN_STATUS_NOT_SUPPORTED;
    if (left != (mode == CUDNN_POINTWISE_CMP_GT) || (left && shift) || seq_q != seq_kv)
      return CUDNN_STATUS_BAD_PARAM;
    break;
  }
  case CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR: {
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SOFTMAX_XDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SOFTMAX_YDESC);
    const nvk_cudnn_backend_attribute *log2 =
        find_attribute(entry, CUDNN_ATTR_OPERATION_SOFTMAX_STATS_LOG2);
    if (log2 && *(const bool *)log2->values)
      REQUIRE_ATTR(CUDNN_ATTR_OPERATION_SOFTMAX_STATS_DESC);
    break;
  }
  case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR: {
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_MODE);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_PHASE);
    const cudnnBackendNormMode_t mode = *(const cudnnBackendNormMode_t *)
        find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_FWD_MODE)->values;
    const cudnnBackendNormFwdPhase_t phase = *(const cudnnBackendNormFwdPhase_t *)
        find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_FWD_PHASE)->values;
    if (phase != CUDNN_NORM_FWD_INFERENCE && phase != CUDNN_NORM_FWD_TRAINING)
      return CUDNN_STATUS_NOT_SUPPORTED;
    if (mode != CUDNN_BATCH_NORM && mode != CUDNN_LAYER_NORM && mode != CUDNN_RMS_NORM)
      return CUDNN_STATUS_NOT_SUPPORTED;
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_XDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_YDESC);
    size_t running_count = 0;
    for (int name = CUDNN_ATTR_OPERATION_NORM_FWD_EXP_AVG_FACTOR_DESC;
         name <= CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_VAR_DESC; ++name)
      running_count += find_attribute(entry, (cudnnBackendAttributeName_t)name) != NULL;
    if (mode == CUDNN_LAYER_NORM || mode == CUDNN_RMS_NORM) {
      REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC);
      const bool mean = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC) != NULL;
      const bool inverse = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC) != NULL;
      const bool scale = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC) != NULL;
      const bool bias = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC) != NULL;
      if (running_count || (phase == CUDNN_NORM_FWD_INFERENCE && (mean || inverse)) ||
          (mode == CUDNN_RMS_NORM && mean) || (mode == CUDNN_LAYER_NORM && bias && !scale))
        return CUDNN_STATUS_BAD_PARAM;
      break;
    }

    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC);
    if (phase == CUDNN_NORM_FWD_INFERENCE) {
      REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC);
      REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC);
      if (find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC))
        return CUDNN_STATUS_BAD_PARAM;
    } else {
      REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC);
    }
    if (running_count != 0 && (running_count != 5 || phase != CUDNN_NORM_FWD_TRAINING))
      return CUDNN_STATUS_BAD_PARAM;
    break;
  }
  case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR: {
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_BWD_MODE);
    const cudnnBackendNormMode_t mode = *(const cudnnBackendNormMode_t *)
        find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_BWD_MODE)->values;
    if (mode != CUDNN_BATCH_NORM && mode != CUDNN_LAYER_NORM && mode != CUDNN_RMS_NORM)
      return CUDNN_STATUS_NOT_SUPPORTED;
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_BWD_XDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC);
    const bool mean = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_BWD_MEAN_DESC) != NULL;
    const bool inverse = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_BWD_INV_VARIANCE_DESC) != NULL;
    if (mode == CUDNN_LAYER_NORM || mode == CUDNN_RMS_NORM) {
      const bool scale = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC) != NULL;
      const bool dscale = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC) != NULL;
      const bool dbias = find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC) != NULL;
      if (find_attribute(entry, CUDNN_ATTR_OPERATION_NORM_BWD_EPSILON_DESC))
        return CUDNN_STATUS_NOT_SUPPORTED;
      if (!inverse || mean != (mode == CUDNN_LAYER_NORM) || (!scale && (dscale || dbias)))
        return CUDNN_STATUS_BAD_PARAM;
      break;
    }
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC);
    if (mean != inverse)
      return CUDNN_STATUS_BAD_PARAM;
    if (!mean)
      REQUIRE_ATTR(CUDNN_ATTR_OPERATION_NORM_BWD_EPSILON_DESC);
    break;
  }
  case CUDNN_BACKEND_RNG_DESCRIPTOR: {
    nvk_cudnn_backend_attribute *distribution_attr =
        find_attribute(entry, CUDNN_ATTR_RNG_DISTRIBUTION);
    const cudnnRngDistribution_t distribution = distribution_attr
        ? *(const cudnnRngDistribution_t *)distribution_attr->values
        : CUDNN_RNG_DISTRIBUTION_BERNOULLI;
    switch (distribution) {
    case CUDNN_RNG_DISTRIBUTION_BERNOULLI: {
      nvk_cudnn_backend_attribute *probability_attr =
          find_attribute(entry, CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY);
      if (!probability_attr)
        return CUDNN_STATUS_BAD_PARAM;
      const double probability = *(const double *)probability_attr->values;
      if (!(probability >= 0.0 && probability <= 1.0))
        return CUDNN_STATUS_BAD_PARAM;
      break;
    }
    case CUDNN_RNG_DISTRIBUTION_NORMAL: {
      nvk_cudnn_backend_attribute *mean_attr =
          find_attribute(entry, CUDNN_ATTR_RNG_NORMAL_DIST_MEAN);
      nvk_cudnn_backend_attribute *deviation_attr =
          find_attribute(entry, CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION);
      if (!mean_attr || !deviation_attr)
        return CUDNN_STATUS_BAD_PARAM;
      const double mean = *(const double *)mean_attr->values;
      const double deviation = *(const double *)deviation_attr->values;
      if (!isfinite(mean) || !isfinite(deviation) || deviation < 0.0)
        return CUDNN_STATUS_BAD_PARAM;
      break;
    }
    case CUDNN_RNG_DISTRIBUTION_UNIFORM: {
      nvk_cudnn_backend_attribute *maximum_attr =
          find_attribute(entry, CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM);
      nvk_cudnn_backend_attribute *minimum_attr =
          find_attribute(entry, CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM);
      if (!maximum_attr || !minimum_attr)
        return CUDNN_STATUS_BAD_PARAM;
      const double maximum = *(const double *)maximum_attr->values;
      const double minimum = *(const double *)minimum_attr->values;
      if (!isfinite(maximum) || !isfinite(minimum) || maximum < minimum)
        return CUDNN_STATUS_BAD_PARAM;
      break;
    }
    default:
      return CUDNN_STATUS_BAD_PARAM;
    }
    break;
  }
  case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RNG_YDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RNG_DESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC);
    for (cudnnBackendAttributeName_t name = CUDNN_ATTR_OPERATION_RNG_YDESC;
         name <= CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC; ++name) {
      nvk_cudnn_backend_attribute *attribute = find_attribute(entry, name);
      if (name == CUDNN_ATTR_OPERATION_RNG_SEED &&
          (!attribute || attribute->type == CUDNN_TYPE_INT64))
        continue;
      if (!attribute || attribute->type != CUDNN_TYPE_BACKEND_DESCRIPTOR)
        return CUDNN_STATUS_BAD_PARAM;
      cudnnBackendDescriptorType_t expected_type =
          name == CUDNN_ATTR_OPERATION_RNG_DESC
              ? CUDNN_BACKEND_RNG_DESCRIPTOR
              : CUDNN_BACKEND_TENSOR_DESCRIPTOR;
      cudnnBackendDescriptor_t child_handle =
          *(cudnnBackendDescriptor_t *)attribute->values;
      struct cudnnBackendDescriptorStruct *child = NULL;
      if (nvk_cudnn_backend_lookup(child_handle, expected_type, false,
                                   &child) != CUDNN_STATUS_SUCCESS)
        return CUDNN_STATUS_BAD_PARAM;
      if ((name == CUDNN_ATTR_OPERATION_RNG_SEED ||
           name == CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC) &&
          !tensor_descriptor_is_scalar(child))
        return CUDNN_STATUS_BAD_PARAM;
    }
    break;
  case CUDNN_BACKEND_REDUCTION_DESCRIPTOR: {
    const nvk_cudnn_backend_attribute *operation =
        find_attribute(entry, CUDNN_ATTR_REDUCTION_OPERATOR);
    if (!operation || operation->count != 1)
      return CUDNN_STATUS_BAD_PARAM;
    REQUIRE_ATTR(CUDNN_ATTR_REDUCTION_COMP_TYPE);
    if (!nvk_cudnn_reduce_graph_operation_supported(
            *(const cudnnReduceTensorOp_t *)operation->values))
      return CUDNN_STATUS_NOT_SUPPORTED;
    break;
  }
  case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_REDUCTION_XDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_REDUCTION_YDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_REDUCTION_DESC);
    break;
  case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RESHAPE_XDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_RESHAPE_YDESC);
    break;
  case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR:
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_MATMUL_ADESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_MATMUL_BDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_MATMUL_CDESC);
    REQUIRE_ATTR(CUDNN_ATTR_OPERATION_MATMUL_DESC);
    break;
  default:
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
#undef REQUIRE_ATTR
  return CUDNN_STATUS_SUCCESS;
}

static bool is_graph_descriptor_type(cudnnBackendDescriptorType_t type)
{
  return type == CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR ||
         type == CUDNN_BACKEND_ENGINE_DESCRIPTOR ||
         type == CUDNN_BACKEND_ENGINECFG_DESCRIPTOR ||
         type == CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR ||
         type == CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR ||
         type == CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR;
}

static cudnnStatus_t backend_create_descriptor_impl(
    cudnnBackendDescriptorType_t descriptorType,
    cudnnBackendDescriptor_t *descriptor)
{
  return nvk_cudnn_backend_create_internal(descriptorType, descriptor);
}

static void mark_destroy_pending(
    struct cudnnBackendDescriptorStruct *entry)
{
  if (!entry)
    return;
  pthread_mutex_lock(&g_backend_registry_lock);
  struct cudnnBackendDescriptorStruct *live =
      find_descriptor_unlocked((cudnnBackendDescriptor_t)entry);
  if (live == entry && entry->destroying) {
    entry->destroying = false;
    entry->destroy_pending = true;
  }
  pthread_mutex_unlock(&g_backend_registry_lock);
}

static cudnnStatus_t destroy_claimed_entry(
    struct cudnnBackendDescriptorStruct *entry)
{
  if (!entry)
    return CUDNN_STATUS_BAD_PARAM;

  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  if (is_graph_descriptor_type(entry->type) || entry->implementation_data) {
    status = nvk_cudnn_graph_destroy_descriptor(
        (cudnnBackendDescriptor_t)entry);
    if (status != CUDNN_STATUS_SUCCESS) {
      pthread_mutex_lock(&g_backend_registry_lock);
      struct cudnnBackendDescriptorStruct *live =
          find_descriptor_unlocked((cudnnBackendDescriptor_t)entry);
      if (live == entry && entry->destroying)
        entry->destroying = false;
      pthread_mutex_unlock(&g_backend_registry_lock);
      return status;
    }
  }

  pthread_mutex_lock(&g_backend_registry_lock);
  struct cudnnBackendDescriptorStruct *live =
      find_descriptor_unlocked((cudnnBackendDescriptor_t)entry);
  struct cudnnBackendDescriptorStruct **link = &g_backend_descriptors;
  while (*link && *link != entry)
    link = &(*link)->next;
  if (live != entry || !*link || !entry->destroying ||
      entry->dependent_count ||
      (!entry->client_released && !entry->auto_destroy_when_unreferenced)) {
    if (live == entry && entry->destroying)
      entry->destroying = false;
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_SUCCESS;
  }
  *link = entry->next;
  if (g_backend_descriptor_count)
    --g_backend_descriptor_count;
  pthread_mutex_unlock(&g_backend_registry_lock);

  for (size_t i = 0; i < entry->attribute_count; ++i) {
    release_child_references(&entry->attributes[i]);
    free(entry->attributes[i].values);
  }
  free(entry->attributes);
  entry->magic = 0;
  free(entry);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t backend_destroy_descriptor_impl(
    cudnnBackendDescriptor_t descriptor)
{
  struct cudnnBackendDescriptorStruct *entry = NULL;
  cudnnStatus_t status = nvk_cudnn_backend_lookup(
      descriptor, (cudnnBackendDescriptorType_t)-1, false, &entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  pthread_mutex_lock(&g_backend_registry_lock);
  if (find_descriptor_unlocked(descriptor) != entry || entry->client_released ||
      entry->destroy_pending || entry->destroying) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  entry->client_released = true;
  bool destroy_now = !entry->dependent_count;
  if (destroy_now) {
    entry->destroy_pending = false;
    entry->destroying = true;
  }
  pthread_mutex_unlock(&g_backend_registry_lock);
  if (!destroy_now)
    return CUDNN_STATUS_SUCCESS;
  status = destroy_claimed_entry(entry);
  if (status != CUDNN_STATUS_SUCCESS) {
    pthread_mutex_lock(&g_backend_registry_lock);
    if (find_descriptor_unlocked(descriptor) == entry) {
      entry->client_released = false;
      entry->destroy_pending = false;
    }
    pthread_mutex_unlock(&g_backend_registry_lock);
  }
  return status;
}

cudnnStatus_t nvk_cudnn_backend_retain_internal(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendDescriptorType_t expected_type)
{
  if (!descriptor)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  /* Driver graph clone/instantiate invokes this while its own graph lock is
   * held. The graph layer has already verified the graph's CUDA context; do
   * not impose a creator-thread check or enter the public cuDNN API lock here. */
  pthread_mutex_lock(&g_backend_registry_lock);
  struct cudnnBackendDescriptorStruct *entry =
      find_descriptor_unlocked(descriptor);
  if (!entry || entry->magic != NVK_CUDNN_BACKEND_MAGIC ||
      entry->destroying || entry->destroy_pending ||
      (entry->client_released && !entry->dependent_count)) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (expected_type != (cudnnBackendDescriptorType_t)-1 &&
      entry->type != expected_type) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE;
  }
  if (!entry->finalized) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
  }
  if (entry->dependent_count == SIZE_MAX) {
    pthread_mutex_unlock(&g_backend_registry_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  ++entry->dependent_count;
  pthread_mutex_unlock(&g_backend_registry_lock);
  return CUDNN_STATUS_SUCCESS;
}

void nvk_cudnn_backend_release_internal(void *descriptor)
{
  if (!descriptor)
    return;
  struct cudnnBackendDescriptorStruct *claimed = NULL;
  pthread_mutex_lock(&g_backend_registry_lock);
  struct cudnnBackendDescriptorStruct *entry =
      find_descriptor_unlocked((cudnnBackendDescriptor_t)descriptor);
  if (entry && entry->dependent_count) {
    --entry->dependent_count;
    if (!entry->dependent_count && !entry->destroying &&
        (entry->client_released || entry->auto_destroy_when_unreferenced)) {
      if (nvk_cudnn_api_lock_active_count() != 0) {
        /* Public lookups borrow entry pointers under the component API guard.
         * Defer their destruction until the last such call has left. */
        entry->destroy_pending = true;
      } else {
        entry->destroy_pending = false;
        entry->destroying = true;
        claimed = entry;
      }
    }
  }
  pthread_mutex_unlock(&g_backend_registry_lock);
  if (claimed && destroy_claimed_entry(claimed) != CUDNN_STATUS_SUCCESS)
    mark_destroy_pending(claimed);
}

void nvk_cudnn_backend_reap_pending_internal(void)
{
  if (nvk_cudnn_api_lock_active_count() != 0)
    return;
  for (;;) {
    struct cudnnBackendDescriptorStruct *claimed = NULL;
    pthread_mutex_lock(&g_backend_registry_lock);
    if (nvk_cudnn_api_lock_active_count() == 0) {
      for (struct cudnnBackendDescriptorStruct *entry = g_backend_descriptors;
           entry; entry = entry->next) {
        if (entry->destroy_pending && !entry->destroying &&
            !entry->dependent_count &&
            (entry->client_released || entry->auto_destroy_when_unreferenced)) {
          entry->destroy_pending = false;
          entry->destroying = true;
          claimed = entry;
          break;
        }
      }
    }
    pthread_mutex_unlock(&g_backend_registry_lock);
    if (!claimed)
      return;
    if (destroy_claimed_entry(claimed) != CUDNN_STATUS_SUCCESS) {
      mark_destroy_pending(claimed);
      return;
    }
  }
}

static cudnnStatus_t backend_set_attribute_impl(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType, int64_t elementCount,
    const void *arrayOfElements)
{
  return set_attribute(descriptor, attributeName, attributeType, elementCount,
                       arrayOfElements, false);
}

static cudnnStatus_t backend_get_attribute_impl(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType,
    int64_t requestedElementCount, int64_t *elementCount,
    void *arrayOfElements)
{
  if (requestedElementCount < 0)
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
  bool cache_query_input =
      attributeName == CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED;
  if (!elementCount &&
      (requestedElementCount == 0 || !arrayOfElements || cache_query_input))
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  int64_t local_element_count = 0;
  int64_t *result_count = elementCount ? elementCount : &local_element_count;
  *result_count = 0;
  struct cudnnBackendDescriptorStruct *entry = NULL;
  cudnnStatus_t status = nvk_cudnn_backend_lookup(
      descriptor, (cudnnBackendDescriptorType_t)-1, true, &entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (entry->client_released)
    return CUDNN_STATUS_BAD_PARAM;

  const void *values = NULL;
  int64_t count = 0;
  const bool engine_note_query =
      attributeName == CUDNN_ATTR_ENGINE_NUMERICAL_NOTE ||
      attributeName == CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE;
  bool graph_attribute =
      attributeType == CUDNN_TYPE_BACKEND_DESCRIPTOR ||
      engine_note_query ||
      attributeName == CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE ||
      attributeName == CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED ||
      attributeName == CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION ||
      attributeName == CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE;
  if (graph_attribute) {
    count = (!arrayOfElements && !cache_query_input)
                ? 0
                : requestedElementCount;
    status = nvk_cudnn_graph_get_attribute(
        descriptor, attributeName, attributeType, &count, arrayOfElements);
    if (status != CUDNN_STATUS_NOT_SUPPORTED) {
      *result_count = count;
      if (status == CUDNN_STATUS_SUCCESS && requestedElementCount > 0 &&
          !arrayOfElements && !cache_query_input && !engine_note_query &&
          count > 0)
        return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
      return status;
    }
  }
  status = nvk_cudnn_backend_get_attribute_data(
      descriptor, attributeName, attributeType, &values, &count);
  if (status == CUDNN_STATUS_NOT_SUPPORTED) {
    count = (!arrayOfElements &&
             attributeName !=
                 CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED)
                ? 0
                : requestedElementCount;
    status = nvk_cudnn_graph_get_attribute(descriptor, attributeName,
                                           attributeType, &count,
                                           arrayOfElements);
    if (status != CUDNN_STATUS_NOT_SUPPORTED) {
      *result_count = count;
      if (status == CUDNN_STATUS_SUCCESS && requestedElementCount > 0 &&
          !arrayOfElements &&
          attributeName !=
              CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED &&
          count > 0)
        return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    }
    return status;
  }
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (values) {
    *result_count = count;
    if (requestedElementCount == 0)
      return CUDNN_STATUS_SUCCESS;
    if (!arrayOfElements)
      return count == 0 ? CUDNN_STATUS_SUCCESS
                        : CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    size_t element_size = attribute_type_size(attributeType);
    if (!element_size || (uint64_t)count > SIZE_MAX / element_size)
      return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
    int64_t copy_count = requestedElementCount < count
                             ? requestedElementCount
                             : count;
    memcpy(arrayOfElements, values, (size_t)copy_count * element_size);
    return CUDNN_STATUS_SUCCESS;
  }
  *result_count = count;
  return status;
}

static cudnnStatus_t backend_finalize_impl(
    cudnnBackendDescriptor_t descriptor)
{
  struct cudnnBackendDescriptorStruct *entry = NULL;
  cudnnStatus_t status = nvk_cudnn_backend_lookup(
      descriptor, (cudnnBackendDescriptorType_t)-1, false, &entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (entry->client_released)
    return CUDNN_STATUS_BAD_PARAM;
  if (entry->finalized)
    return CUDNN_STATUS_BAD_PARAM;
  status = validate_child_attributes(entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (is_graph_descriptor_type(entry->type)) {
    status = nvk_cudnn_graph_finalize_descriptor(descriptor);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    (void)nvk_cudnn_backend_lookup(descriptor,
                                   (cudnnBackendDescriptorType_t)-1, false,
                                   &entry);
    return entry && entry->finalized ? CUDNN_STATUS_SUCCESS
                                     : nvk_cudnn_backend_mark_finalized(
                                           descriptor);
  }
  status = validate_required_attributes(entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return nvk_cudnn_backend_mark_finalized(descriptor);
}

static cudnnStatus_t backend_initialize_impl(
    cudnnBackendDescriptor_t descriptor)
{
  struct cudnnBackendDescriptorStruct *entry = NULL;
  cudnnStatus_t status = nvk_cudnn_backend_lookup(
      descriptor, (cudnnBackendDescriptorType_t)-1, false, &entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (entry->client_released)
    return CUDNN_STATUS_BAD_PARAM;
  (void)entry;
  return CUDNN_STATUS_NOT_SUPPORTED;
}

static cudnnStatus_t record_backend_error(cudnnStatus_t status,
                                         const char *operation,
                                         const char *detail)
{
  if (status != CUDNN_STATUS_SUCCESS)
    nvk_cudnn_error_record(status, operation, detail);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBackendCreateDescriptor(
    cudnnBackendDescriptorType_t descriptorType,
    cudnnBackendDescriptor_t *descriptor)
{
  NVK_CUDNN_API_GUARD();
  return record_backend_error(
      backend_create_descriptor_impl(descriptorType, descriptor),
      "cudnnBackendCreateDescriptor", "descriptor creation failed");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBackendDestroyDescriptor(
    cudnnBackendDescriptor_t descriptor)
{
  NVK_CUDNN_API_GUARD();
  return record_backend_error(
      backend_destroy_descriptor_impl(descriptor),
      "cudnnBackendDestroyDescriptor", "descriptor destruction failed");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBackendSetAttribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType, int64_t elementCount,
    const void *arrayOfElements)
{
  NVK_CUDNN_API_GUARD();
  return record_backend_error(
      backend_set_attribute_impl(descriptor, attributeName, attributeType,
                                 elementCount, arrayOfElements),
      "cudnnBackendSetAttribute", "attribute validation failed");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBackendGetAttribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType,
    int64_t requestedElementCount, int64_t *elementCount,
    void *arrayOfElements)
{
  NVK_CUDNN_API_GUARD();
  return record_backend_error(
      backend_get_attribute_impl(descriptor, attributeName, attributeType,
                                 requestedElementCount, elementCount,
                                 arrayOfElements),
      "cudnnBackendGetAttribute", "attribute query failed");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnBackendFinalize(cudnnBackendDescriptor_t descriptor)
{
  NVK_CUDNN_API_GUARD();
  return record_backend_error(backend_finalize_impl(descriptor),
                              "cudnnBackendFinalize",
                              "descriptor validation failed");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnBackendInitialize(cudnnBackendDescriptor_t descriptor)
{
  NVK_CUDNN_API_GUARD();
  return record_backend_error(backend_initialize_impl(descriptor),
                              "cudnnBackendInitialize",
                              "legacy descriptor initialization is unsupported");
}
