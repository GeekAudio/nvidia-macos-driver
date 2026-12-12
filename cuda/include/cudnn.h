#ifndef NVK_CUDNN_COMPAT_CUDNN_H
#define NVK_CUDNN_COMPAT_CUDNN_H

/* Legacy cuDNN API subset with enum values and signatures matching the
 * cuDNN 9.28.1 public headers. This compatibility library is not NVIDIA
 * cuDNN and intentionally does not define vendor CUDNN_VERSION macros. */
#include <cuda_runtime_api.h>
#include "library_types.h"
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define CUDNNWINAPI __stdcall
#define CUDNNAPI __declspec(dllexport)
#else
#define CUDNNWINAPI
#define CUDNNAPI __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  CUDNN_STATUS_SUCCESS = 0,
  CUDNN_STATUS_NOT_INITIALIZED = 1001,
  CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH = 1002,
  CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH = 1003,
  CUDNN_STATUS_DEPRECATED = 1004,
  CUDNN_STATUS_LICENSE_ERROR = 1005,
  CUDNN_STATUS_RUNTIME_IN_PROGRESS = 1006,
  CUDNN_STATUS_RUNTIME_FP_OVERFLOW = 1007,
  CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED = 1008,

  CUDNN_STATUS_BAD_PARAM = 2000,
  CUDNN_STATUS_INVALID_VALUE = 2001,
  CUDNN_STATUS_BAD_PARAM_NULL_POINTER = 2002,
  CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER = 2003,
  CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED = 2004,
  CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND = 2005,
  CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT = 2006,
  CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH = 2007,
  CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH = 2008,
  CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES = 2009,
  CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE = 2010,
  CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH = 2011,
  CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE = 2012,

  CUDNN_STATUS_NOT_SUPPORTED = 3000,
  CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN = 3001,
  CUDNN_STATUS_NOT_SUPPORTED_SHAPE = 3002,
  CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE = 3003,
  CUDNN_STATUS_NOT_SUPPORTED_LAYOUT = 3004,
  CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER = 3005,
  CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART = 3006,
  CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH = 3007,
  CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING = 3008,
  CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE = 3009,
  CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT = 3010,
  CUDNN_STATUS_NOT_SUPPORTED_PADDING = 3011,
  CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM = 3012,
  CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API = 3013,
  CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE = 3014,

  CUDNN_STATUS_INTERNAL_ERROR = 4000,
  CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED = 4001,
  CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE = 4002,
  CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED = 4003,
  CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED = 4004,
  CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM = 4005,
  CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED = 4006,

  CUDNN_STATUS_EXECUTION_FAILED = 5000,
  CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER = 5001,
  CUDNN_STATUS_EXECUTION_FAILED_CUBLAS = 5002,
  CUDNN_STATUS_EXECUTION_FAILED_CUDART = 5003,
  CUDNN_STATUS_EXECUTION_FAILED_CURAND = 5004,

  /* Deprecated aliases retained by cuDNN 9.28.1. */
  CUDNN_STATUS_ALLOC_FAILED =
      CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED,
  CUDNN_STATUS_ARCH_MISMATCH = CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH,
  CUDNN_STATUS_MAPPING_ERROR =
      CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED,
  CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING =
      CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING,
  CUDNN_STATUS_VERSION_MISMATCH = CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH
} cudnnStatus_t;

#define CUDNN_STATUS_FULL_ERROR_CODE(category, specific_err)                   \
  ((cudnnStatus_t)(0 + (category) + (specific_err)))
#define CUDNN_STATUS_CATEGORY(full_error_code) ((full_error_code) / 1000 * 1000)
#define CUDNN_STATUS_SPECIFIC_ERROR(full_error_code) ((full_error_code) % 1000)

typedef enum {
  CUDNN_DATA_FLOAT = 0,
  CUDNN_DATA_DOUBLE = 1,
  CUDNN_DATA_HALF = 2,
  CUDNN_DATA_INT8 = 3,
  CUDNN_DATA_INT32 = 4,
  CUDNN_DATA_INT8x4 = 5,
  CUDNN_DATA_UINT8 = 6,
  CUDNN_DATA_UINT8x4 = 7,
  CUDNN_DATA_INT8x32 = 8,
  CUDNN_DATA_BFLOAT16 = 9,
  CUDNN_DATA_INT64 = 10,
  CUDNN_DATA_BOOLEAN = 11,
  CUDNN_DATA_FP8_E4M3 = 12,
  CUDNN_DATA_FP8_E5M2 = 13,
  CUDNN_DATA_FAST_FLOAT_FOR_FP8 = 14,
  CUDNN_DATA_FP8_E8M0 = 15,
  CUDNN_DATA_FP4_E2M1 = 16,
  CUDNN_DATA_INT4 = 17,
  CUDNN_DATA_UINT4 = 18,
  CUDNN_DATA_UINT32 = 19,
  CUDNN_DATA_COMPLEX_FP32 = 20,
  CUDNN_DATA_COMPLEX_FP64 = 21,
  CUDNN_DATA_BYTE_BOOLEAN = 22,
  CUDNN_DATA_FP8_E5M3 = 23
} cudnnDataType_t;

typedef enum {
  CUDNN_TENSOR_NCHW = 0,
  CUDNN_TENSOR_NHWC = 1,
  CUDNN_TENSOR_NCHW_VECT_C = 2
} cudnnTensorFormat_t;

typedef enum {
  CUDNN_TRANSFORM_FOLD = 0U,
  CUDNN_TRANSFORM_UNFOLD = 1U
} cudnnFoldingDirection_t;

typedef enum {
  CUDNN_CONVOLUTION = 0,
  CUDNN_CROSS_CORRELATION = 1
} cudnnConvolutionMode_t;

typedef enum {
  CUDNN_NOT_PROPAGATE_NAN = 0,
  CUDNN_PROPAGATE_NAN = 1
} cudnnNanPropagation_t;

/* cuDNN 9 CTC loss normalization and out-of-bounds gradient behavior. */
typedef enum {
  CUDNN_LOSS_NORMALIZATION_NONE = 0,
  CUDNN_LOSS_NORMALIZATION_SOFTMAX = 1
} cudnnLossNormalizationMode_t;

typedef enum {
  CUDNN_CTC_ZERO_OOB_GRADIENTS = 0,
  CUDNN_CTC_SKIP_OOB_GRADIENTS = 1
} cudnnCTCGradMode_t;

typedef enum {
  CUDNN_CTC_LOSS_ALGO_DETERMINISTIC = 0,
  CUDNN_CTC_LOSS_ALGO_NON_DETERMINISTIC = 1
} cudnnCTCLossAlgo_t;

typedef enum {
  CUDNN_OP_TENSOR_ADD = 0,
  CUDNN_OP_TENSOR_MUL = 1,
  CUDNN_OP_TENSOR_MIN = 2,
  CUDNN_OP_TENSOR_MAX = 3,
  CUDNN_OP_TENSOR_SQRT = 4,
  CUDNN_OP_TENSOR_NOT = 5
} cudnnOpTensorOp_t;

/* cuDNN 9.28.1 legacy spatial-transformer sampler. */
typedef enum {
  CUDNN_SAMPLER_BILINEAR = 0
} cudnnSamplerType_t;

typedef enum {
  CUDNN_BATCHNORM_PER_ACTIVATION = 0,
  CUDNN_BATCHNORM_SPATIAL = 1,
  CUDNN_BATCHNORM_SPATIAL_PERSISTENT = 2
} cudnnBatchNormMode_t;

typedef enum {
  CUDNN_BATCHNORM_OPS_BN = 0,
  CUDNN_BATCHNORM_OPS_BN_ACTIVATION = 1,
  CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION = 2
} cudnnBatchNormOps_t;

/* cuDNN 9.28.1 legacy FusedOps ABI. This compatibility layer currently
 * executes CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE only. */
typedef enum {
  CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS = 0,
  CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD = 1,
  CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING = 2,
  CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE = 3,
  CUDNN_FUSED_CONV_SCALE_BIAS_ADD_ACTIVATION = 4,
  CUDNN_FUSED_SCALE_BIAS_ADD_ACTIVATION_GEN_BITMASK = 5,
  CUDNN_FUSED_DACTIVATION_FORK_DBATCHNORM = 6
} cudnnFusedOps_t;

typedef enum {
  CUDNN_PARAM_XDESC = 0,
  CUDNN_PARAM_XDATA_PLACEHOLDER = 1,
  CUDNN_PARAM_BN_MODE = 2,
  CUDNN_PARAM_BN_EQSCALEBIAS_DESC = 3,
  CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER = 4,
  CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER = 5,
  CUDNN_PARAM_ACTIVATION_DESC = 6,
  CUDNN_PARAM_CONV_DESC = 7,
  CUDNN_PARAM_WDESC = 8,
  CUDNN_PARAM_WDATA_PLACEHOLDER = 9,
  CUDNN_PARAM_DWDESC = 10,
  CUDNN_PARAM_DWDATA_PLACEHOLDER = 11,
  CUDNN_PARAM_YDESC = 12,
  CUDNN_PARAM_YDATA_PLACEHOLDER = 13,
  CUDNN_PARAM_DYDESC = 14,
  CUDNN_PARAM_DYDATA_PLACEHOLDER = 15,
  CUDNN_PARAM_YSTATS_DESC = 16,
  CUDNN_PARAM_YSUM_PLACEHOLDER = 17,
  CUDNN_PARAM_YSQSUM_PLACEHOLDER = 18,
  CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC = 19,
  CUDNN_PARAM_BN_SCALE_PLACEHOLDER = 20,
  CUDNN_PARAM_BN_BIAS_PLACEHOLDER = 21,
  CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER = 22,
  CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER = 23,
  CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER = 24,
  CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER = 25,
  CUDNN_PARAM_ZDESC = 26,
  CUDNN_PARAM_ZDATA_PLACEHOLDER = 27,
  CUDNN_PARAM_BN_Z_EQSCALEBIAS_DESC = 28,
  CUDNN_PARAM_BN_Z_EQSCALE_PLACEHOLDER = 29,
  CUDNN_PARAM_BN_Z_EQBIAS_PLACEHOLDER = 30,
  CUDNN_PARAM_ACTIVATION_BITMASK_DESC = 31,
  CUDNN_PARAM_ACTIVATION_BITMASK_PLACEHOLDER = 32,
  CUDNN_PARAM_DXDESC = 33,
  CUDNN_PARAM_DXDATA_PLACEHOLDER = 34,
  CUDNN_PARAM_DZDESC = 35,
  CUDNN_PARAM_DZDATA_PLACEHOLDER = 36,
  CUDNN_PARAM_BN_DSCALE_PLACEHOLDER = 37,
  CUDNN_PARAM_BN_DBIAS_PLACEHOLDER = 38
} cudnnFusedOpsConstParamLabel_t;

typedef enum {
  CUDNN_PTR_NULL = 0,
  CUDNN_PTR_ELEM_ALIGNED = 1,
  CUDNN_PTR_16B_ALIGNED = 2
} cudnnFusedOpsPointerPlaceHolder_t;

typedef enum {
  CUDNN_PTR_XDATA = 0,
  CUDNN_PTR_BN_EQSCALE = 1,
  CUDNN_PTR_BN_EQBIAS = 2,
  CUDNN_PTR_WDATA = 3,
  CUDNN_PTR_DWDATA = 4,
  CUDNN_PTR_YDATA = 5,
  CUDNN_PTR_DYDATA = 6,
  CUDNN_PTR_YSUM = 7,
  CUDNN_PTR_YSQSUM = 8,
  CUDNN_PTR_WORKSPACE = 9,
  CUDNN_PTR_BN_SCALE = 10,
  CUDNN_PTR_BN_BIAS = 11,
  CUDNN_PTR_BN_SAVED_MEAN = 12,
  CUDNN_PTR_BN_SAVED_INVSTD = 13,
  CUDNN_PTR_BN_RUNNING_MEAN = 14,
  CUDNN_PTR_BN_RUNNING_VAR = 15,
  CUDNN_PTR_ZDATA = 16,
  CUDNN_PTR_BN_Z_EQSCALE = 17,
  CUDNN_PTR_BN_Z_EQBIAS = 18,
  CUDNN_PTR_ACTIVATION_BITMASK = 19,
  CUDNN_PTR_DXDATA = 20,
  CUDNN_PTR_DZDATA = 21,
  CUDNN_PTR_BN_DSCALE = 22,
  CUDNN_PTR_BN_DBIAS = 23,
  CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES = 100,
  CUDNN_SCALAR_INT64_T_BN_ACCUMULATION_COUNT = 101,
  CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR = 102,
  CUDNN_SCALAR_DOUBLE_BN_EPSILON = 103
} cudnnFusedOpsVariantParamLabel_t;

typedef enum {
  CUDNN_NORM_PER_ACTIVATION = 0,
  CUDNN_NORM_PER_CHANNEL = 1
} cudnnNormMode_t;

typedef enum {
  CUDNN_NORM_ALGO_STANDARD = 0,
  CUDNN_NORM_ALGO_PERSIST = 1
} cudnnNormAlgo_t;

typedef enum {
  CUDNN_NORM_OPS_NORM = 0,
  CUDNN_NORM_OPS_NORM_ACTIVATION = 1,
  CUDNN_NORM_OPS_NORM_ADD_ACTIVATION = 2
} cudnnNormOps_t;

#define CUDNN_BN_MIN_EPSILON 0.0

typedef enum {
  CUDNN_POOLING_MAX = 0,
  CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING = 1,
  CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING = 2,
  CUDNN_POOLING_MAX_DETERMINISTIC = 3
} cudnnPoolingMode_t;

typedef enum {
  CUDNN_REDUCE_TENSOR_ADD = 0,
  CUDNN_REDUCE_TENSOR_MUL = 1,
  CUDNN_REDUCE_TENSOR_MIN = 2,
  CUDNN_REDUCE_TENSOR_MAX = 3,
  CUDNN_REDUCE_TENSOR_AMAX = 4,
  CUDNN_REDUCE_TENSOR_AVG = 5,
  CUDNN_REDUCE_TENSOR_NORM1 = 6,
  CUDNN_REDUCE_TENSOR_NORM2 = 7,
  CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS = 8
} cudnnReduceTensorOp_t;

typedef enum {
  CUDNN_REDUCE_TENSOR_NO_INDICES = 0,
  CUDNN_REDUCE_TENSOR_FLATTENED_INDICES = 1
} cudnnReduceTensorIndices_t;

typedef enum {
  CUDNN_32BIT_INDICES = 0,
  CUDNN_64BIT_INDICES = 1,
  CUDNN_16BIT_INDICES = 2,
  CUDNN_8BIT_INDICES = 3
} cudnnIndicesType_t;

typedef enum {
  CUDNN_ACTIVATION_SIGMOID = 0,
  CUDNN_ACTIVATION_RELU = 1,
  CUDNN_ACTIVATION_TANH = 2,
  CUDNN_ACTIVATION_CLIPPED_RELU = 3,
  CUDNN_ACTIVATION_ELU = 4,
  CUDNN_ACTIVATION_IDENTITY = 5,
  CUDNN_ACTIVATION_SWISH = 6
} cudnnActivationMode_t;

typedef enum {
  CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM = 0,
  CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM = 1,
  CUDNN_CONVOLUTION_FWD_ALGO_GEMM = 2,
  CUDNN_CONVOLUTION_FWD_ALGO_DIRECT = 3,
  CUDNN_CONVOLUTION_FWD_ALGO_FFT = 4,
  CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING = 5,
  CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD = 6,
  CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED = 7,
  CUDNN_CONVOLUTION_FWD_ALGO_COUNT = 8
} cudnnConvolutionFwdAlgo_t;

typedef enum {
  CUDNN_DEFAULT_MATH = 0,
  CUDNN_TENSOR_OP_MATH = 1,
  CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION = 2,
  CUDNN_FMA_MATH = 3
} cudnnMathType_t;

typedef enum {
  CUDNN_NON_DETERMINISTIC = 0,
  CUDNN_DETERMINISTIC = 1
} cudnnDeterminism_t;

/* Deprecated cuDNN 9 convolution filter-reordering mode. */
typedef enum {
  CUDNN_DEFAULT_REORDER = 0,
  CUDNN_NO_REORDER = 1
} cudnnReorderType_t;

typedef struct cudnnConvolutionFwdAlgoPerfStruct {
  cudnnConvolutionFwdAlgo_t algo;
  cudnnStatus_t status;
  float time;
  size_t memory;
  cudnnDeterminism_t determinism;
  cudnnMathType_t mathType;
  int reserved[3];
} cudnnConvolutionFwdAlgoPerf_t;

typedef struct cudnnContext *cudnnHandle_t;
typedef struct cudnnActivationStruct *cudnnActivationDescriptor_t;
typedef struct cudnnDropoutStruct *cudnnDropoutDescriptor_t;
typedef struct cudnnPoolingStruct *cudnnPoolingDescriptor_t;
typedef struct cudnnReduceTensorStruct *cudnnReduceTensorDescriptor_t;
typedef struct cudnnTensorStruct *cudnnTensorDescriptor_t;
typedef struct cudnnOpTensorStruct *cudnnOpTensorDescriptor_t;
typedef struct cudnnFilterStruct *cudnnFilterDescriptor_t;
typedef struct cudnnConvolutionStruct *cudnnConvolutionDescriptor_t;
typedef struct cudnnLRNStruct *cudnnLRNDescriptor_t;
typedef struct cudnnTensorTransformStruct *cudnnTensorTransformDescriptor_t;
typedef struct cudnnSeqDataStruct *cudnnSeqDataDescriptor_t;
struct cudnnRNNStruct;
typedef struct cudnnRNNStruct *cudnnRNNDescriptor_t;
struct cudnnRNNDataStruct;
typedef struct cudnnRNNDataStruct *cudnnRNNDataDescriptor_t;
typedef struct cudnnSpatialTransformerStruct *cudnnSpatialTransformerDescriptor_t;
typedef struct cudnnCTCLossStruct *cudnnCTCLossDescriptor_t;
typedef struct cudnnFusedOpsConstParamPackStruct *cudnnFusedOpsConstParamPack_t;
typedef struct cudnnFusedOpsPlanStruct *cudnnFusedOpsPlan_t;
typedef struct cudnnFusedOpsVariantParamPackStruct
    *cudnnFusedOpsVariantParamPack_t;

typedef enum {
  CUDNN_SEQDATA_TIME_DIM = 0,
  CUDNN_SEQDATA_BATCH_DIM = 1,
  CUDNN_SEQDATA_BEAM_DIM = 2,
  CUDNN_SEQDATA_VECT_DIM = 3
} cudnnSeqDataAxis_t;

#define CUDNN_SEQDATA_DIM_COUNT 4

/* cuDNN 9.28.1 legacy RNN descriptor metadata. */
typedef enum {
  CUDNN_RNN_ALGO_STANDARD = 0,
  CUDNN_RNN_ALGO_PERSIST_STATIC = 1,
  CUDNN_RNN_ALGO_PERSIST_DYNAMIC = 2,
  CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H = 3,
  CUDNN_RNN_ALGO_COUNT = 4
} cudnnRNNAlgo_t;

typedef enum {
  CUDNN_RNN_RELU = 0,
  CUDNN_RNN_TANH = 1,
  CUDNN_LSTM = 2,
  CUDNN_GRU = 3
} cudnnRNNMode_t;

typedef enum {
  CUDNN_RNN_NO_BIAS = 0,
  CUDNN_RNN_SINGLE_INP_BIAS = 1,
  CUDNN_RNN_DOUBLE_BIAS = 2,
  CUDNN_RNN_SINGLE_REC_BIAS = 3
} cudnnRNNBiasMode_t;

typedef enum {
  CUDNN_UNIDIRECTIONAL = 0,
  CUDNN_BIDIRECTIONAL = 1
} cudnnDirectionMode_t;

typedef enum {
  CUDNN_LINEAR_INPUT = 0,
  CUDNN_SKIP_INPUT = 1
} cudnnRNNInputMode_t;

typedef enum {
  CUDNN_RNN_CLIP_NONE = 0,
  CUDNN_RNN_CLIP_MINMAX = 1
} cudnnRNNClipMode_t;

typedef enum {
  CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED = 0,
  CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED = 1,
  CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED = 2
} cudnnRNNDataLayout_t;

#define CUDNN_RNN_PADDED_IO_DISABLED 0
#define CUDNN_RNN_PADDED_IO_ENABLED (1U << 0)

#define CUDNN_LRN_MIN_N 1
#define CUDNN_LRN_MAX_N 16
#define CUDNN_LRN_MIN_K 1e-5
#define CUDNN_LRN_MIN_BETA 0.01

typedef enum {
  CUDNN_LRN_CROSS_CHANNEL_DIM1 = 0
} cudnnLRNMode_t;

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreate(cudnnHandle_t *handle);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroy(cudnnHandle_t handle);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetStream(cudnnHandle_t handle,
                                                 cudaStream_t stream_id);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetStream(cudnnHandle_t handle,
                                                 cudaStream_t *stream_id);
/* Version of the public cuDNN ABI targeted by this compatibility subset. */
CUDNNAPI size_t CUDNNWINAPI cudnnGetVersion(void);
CUDNNAPI size_t CUDNNWINAPI cudnnGetMaxDeviceVersion(void);
CUDNNAPI size_t CUDNNWINAPI cudnnGetCudartVersion(void);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetProperty(
    libraryPropertyType type, int *value);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnAdvVersionCheck(void);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGraphVersionCheck(void);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCnnVersionCheck(void);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnOpsVersionCheck(void);
CUDNNAPI const char *CUDNNWINAPI cudnnGetErrorString(cudnnStatus_t status);

/* Legacy host-only sequence descriptor metadata; RNN and attention execution
 * APIs are not implied by these descriptor operations. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateSeqDataDescriptor(cudnnSeqDataDescriptor_t *seq_data_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroySeqDataDescriptor(cudnnSeqDataDescriptor_t seq_data_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetSeqDataDescriptor(cudnnSeqDataDescriptor_t seq_data_desc,
                          cudnnDataType_t data_type, int nb_dims,
                          const int dim_a[], const cudnnSeqDataAxis_t axes[],
                          size_t seq_length_array_size,
                          const int seq_length_array[], void *padding_fill);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetSeqDataDescriptor(const cudnnSeqDataDescriptor_t seq_data_desc,
                          cudnnDataType_t *data_type, int *nb_dims,
                          int nb_dims_requested, int dim_a[],
                          cudnnSeqDataAxis_t axes[],
                          size_t *seq_length_array_size,
                          size_t seq_length_size_requested,
                          int seq_length_array[], void *padding_fill);

/* Host-side metadata for legacy RNN descriptors and clip modes. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateRNNDataDescriptor(cudnnRNNDataDescriptor_t *rnn_data_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyRNNDataDescriptor(cudnnRNNDataDescriptor_t rnn_data_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetRNNDataDescriptor(cudnnRNNDataDescriptor_t rnn_data_desc,
                          cudnnDataType_t data_type,
                          cudnnRNNDataLayout_t layout,
                          int max_seq_length, int batch_size, int vector_size,
                          const int sequence_lengths[], void *padding_fill);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNDataDescriptor(cudnnRNNDataDescriptor_t rnn_data_desc,
                          cudnnDataType_t *data_type,
                          cudnnRNNDataLayout_t *layout,
                          int *max_seq_length, int *batch_size, int *vector_size,
                          int array_length_requested, int sequence_lengths[],
                          void *padding_fill);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateRNNDescriptor(cudnnRNNDescriptor_t *rnn_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyRNNDescriptor(cudnnRNNDescriptor_t rnn_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetRNNDescriptor_v8(cudnnRNNDescriptor_t rnn_desc,
                         cudnnRNNAlgo_t algo, cudnnRNNMode_t cell_mode,
                         cudnnRNNBiasMode_t bias_mode,
                         cudnnDirectionMode_t direction_mode,
                         cudnnRNNInputMode_t input_mode,
                         cudnnDataType_t data_type, cudnnDataType_t math_precision,
                         cudnnMathType_t math_type, int32_t input_size,
                         int32_t hidden_size, int32_t projection_size,
                         int32_t num_layers,
                         cudnnDropoutDescriptor_t dropout_desc,
                         uint32_t aux_flags);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNDescriptor_v8(cudnnRNNDescriptor_t rnn_desc,
                         cudnnRNNAlgo_t *algo, cudnnRNNMode_t *cell_mode,
                         cudnnRNNBiasMode_t *bias_mode,
                         cudnnDirectionMode_t *direction_mode,
                         cudnnRNNInputMode_t *input_mode,
                         cudnnDataType_t *data_type,
                         cudnnDataType_t *math_precision,
                         cudnnMathType_t *math_type, int32_t *input_size,
                         int32_t *hidden_size, int32_t *projection_size,
                         int32_t *num_layers,
                         cudnnDropoutDescriptor_t *dropout_desc,
                         uint32_t *aux_flags);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnBuildRNNDynamic(cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
                     int32_t mini_batch);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNSetClip_v8(cudnnRNNDescriptor_t rnn_desc,
                   cudnnRNNClipMode_t clip_mode,
                   cudnnNanPropagation_t clip_nan_option, double left_clip,
                   double right_clip);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNGetClip_v8(cudnnRNNDescriptor_t rnn_desc,
                   cudnnRNNClipMode_t *clip_mode,
                   cudnnNanPropagation_t *clip_nan_option, double *left_clip,
                   double *right_clip);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNSetClip_v9(cudnnRNNDescriptor_t rnn_desc,
                   cudnnRNNClipMode_t clip_mode, double left_clip,
                   double right_clip);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNGetClip_v9(cudnnRNNDescriptor_t rnn_desc,
                   cudnnRNNClipMode_t *clip_mode, double *left_clip,
                   double *right_clip);

/* cuDNN 9.28.1 RNN forward mode. */
typedef enum {
  CUDNN_FWD_MODE_INFERENCE = 0,
  CUDNN_FWD_MODE_TRAINING = 1
} cudnnForwardMode_t;

/* Legacy RNN weight queries and forward execution. The current execution
 * subset accepts FP32, one-layer, unidirectional, unprojected LSTM inference
 * and training, plus vanilla TANH inference, with the standard algorithm and
 * double bias. Unsupported configurations return CUDNN_STATUS_NOT_SUPPORTED
 * before writing device outputs. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNWeightSpaceSize(cudnnHandle_t handle,
                           cudnnRNNDescriptor_t rnn_desc,
                           size_t *weight_space_size);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNWeightParams(cudnnHandle_t handle,
                        cudnnRNNDescriptor_t rnn_desc,
                        int32_t pseudo_layer, size_t weight_space_size,
                        const void *weight_space, int32_t linear_layer_id,
                        cudnnTensorDescriptor_t matrix_desc, void **matrix,
                        cudnnTensorDescriptor_t bias_desc, void **bias);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNTempSpaceSizes(cudnnHandle_t handle,
                          cudnnRNNDescriptor_t rnn_desc,
                          cudnnForwardMode_t forward_mode,
                          cudnnRNNDataDescriptor_t x_desc,
                          size_t *work_space_size,
                          size_t *reserve_space_size);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNForward(cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
                cudnnForwardMode_t forward_mode,
                const int32_t device_sequence_lengths[],
                cudnnRNNDataDescriptor_t x_desc, const void *x,
                cudnnRNNDataDescriptor_t y_desc, void *y,
                cudnnTensorDescriptor_t h_desc, const void *hx, void *hy,
                cudnnTensorDescriptor_t c_desc, const void *cx, void *cy,
                size_t weight_space_size, const void *weight_space,
                size_t work_space_size, void *work_space,
                size_t reserve_space_size, void *reserve_space);

/* cuDNN 9.28.1 RNN backward v8 ABI. The supported FP32 single-layer
 * unidirectional LSTM path requires BackwardData before BackwardWeights;
 * backward-data writes gate deltas into the training reserve. */
typedef enum {
  CUDNN_WGRAD_MODE_ADD = 0,
  CUDNN_WGRAD_MODE_SET = 1
} cudnnWgradMode_t;

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNBackwardData_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    const int32_t device_sequence_lengths[], cudnnRNNDataDescriptor_t y_desc,
    const void *y, const void *dy, cudnnRNNDataDescriptor_t x_desc, void *dx,
    cudnnTensorDescriptor_t h_desc, const void *hx, const void *dhy, void *dhx,
    cudnnTensorDescriptor_t c_desc, const void *cx, const void *dcy, void *dcx,
    size_t weight_space_size, const void *weight_space,
    size_t work_space_size, void *work_space, size_t reserve_space_size,
    void *reserve_space);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNBackwardWeights_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    cudnnWgradMode_t add_grad, const int32_t device_sequence_lengths[],
    cudnnRNNDataDescriptor_t x_desc, const void *x,
    cudnnTensorDescriptor_t h_desc, const void *hx,
    cudnnRNNDataDescriptor_t y_desc, const void *y,
    size_t weight_space_size, void *dweight_space,
    size_t work_space_size, void *work_space, size_t reserve_space_size,
    void *reserve_space);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t *tensor_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t tensor_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensor4dDescriptor(
    cudnnTensorDescriptor_t tensor_desc, cudnnTensorFormat_t format,
    cudnnDataType_t data_type, int n, int c, int h, int w);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensor4dDescriptorEx(
    cudnnTensorDescriptor_t tensor_desc, cudnnDataType_t data_type, int n,
    int c, int h, int w, int n_stride, int c_stride, int h_stride,
    int w_stride);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetTensor4dDescriptor(
    const cudnnTensorDescriptor_t tensor_desc, cudnnDataType_t *data_type,
    int *n, int *c, int *h, int *w, int *n_stride, int *c_stride, int *h_stride,
    int *w_stride);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensorNdDescriptor(
    cudnnTensorDescriptor_t tensor_desc, cudnnDataType_t data_type,
    int rank, const int dimensions[], const int strides[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensorNdDescriptorEx(
    cudnnTensorDescriptor_t tensor_desc, cudnnTensorFormat_t format,
    cudnnDataType_t data_type, int rank, const int dimensions[]);
/* Legacy 2D spatial-transformer APIs. This implementation currently accepts
 * FP32 tensors, a rank-4 NCHW/NHWC shape, and bilinear sampling. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateSpatialTransformerDescriptor(
    cudnnSpatialTransformerDescriptor_t *st_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetSpatialTransformerNdDescriptor(
    cudnnSpatialTransformerDescriptor_t st_desc,
    cudnnSamplerType_t sampler_type, cudnnDataType_t data_type,
    int nb_dims, const int dim_a[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroySpatialTransformerDescriptor(
    cudnnSpatialTransformerDescriptor_t st_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSpatialTfGridGeneratorForward(
    cudnnHandle_t handle,
    const cudnnSpatialTransformerDescriptor_t st_desc, const void *theta,
    void *grid);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSpatialTfGridGeneratorBackward(
    cudnnHandle_t handle,
    const cudnnSpatialTransformerDescriptor_t st_desc, const void *dgrid,
    void *dtheta);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSpatialTfSamplerForward(
    cudnnHandle_t handle, cudnnSpatialTransformerDescriptor_t st_desc,
    const void *alpha, const cudnnTensorDescriptor_t x_desc, const void *x,
    const void *grid, const void *beta, cudnnTensorDescriptor_t y_desc,
    void *y);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSpatialTfSamplerBackward(
    cudnnHandle_t handle, cudnnSpatialTransformerDescriptor_t st_desc,
    const void *alpha, const cudnnTensorDescriptor_t x_desc, const void *x,
    const void *beta, const cudnnTensorDescriptor_t dx_desc, void *dx,
    const void *alpha_dgrid, const cudnnTensorDescriptor_t dy_desc,
    const void *dy, const void *grid, const void *beta_dgrid, void *dgrid);
/* Legacy transform subset: rank-4 and rank-5 FP32/FP16/BF16 tensors with
 * matching dimensions and data type. Source/destination strides may differ,
 * but their device-memory ranges must not overlap. Scaling parameters are
 * host floats. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformTensor(
    cudnnHandle_t handle, const void *alpha,
    const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta,
    const cudnnTensorDescriptor_t yDesc, void *y);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformFilter(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t transform_desc,
    const void *alpha, const cudnnFilterDescriptor_t src_desc,
    const void *src_data, const void *beta,
    const cudnnFilterDescriptor_t dest_desc, void *dest_data);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t *transform_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t transform_desc, const uint32_t nb_dims,
    const cudnnTensorFormat_t dest_format, const int32_t pad_before[],
    const int32_t pad_after[], const uint32_t fold[],
    const cudnnFoldingDirection_t direction);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t transform_desc,
    uint32_t nb_dims_requested, cudnnTensorFormat_t *dest_format,
    int32_t pad_before[], int32_t pad_after[], uint32_t fold[],
    cudnnFoldingDirection_t *direction);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t transform_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnInitTransformDest(
    const cudnnTensorTransformDescriptor_t transform_desc,
    const cudnnTensorDescriptor_t src_desc,
    cudnnTensorDescriptor_t dest_desc, size_t *dest_size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformTensorEx(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t transform_desc,
    const void *alpha, const cudnnTensorDescriptor_t src_desc,
    const void *src_data, const void *beta,
    const cudnnTensorDescriptor_t dest_desc, void *dest_data);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnAddTensor(
    cudnnHandle_t handle, const void *alpha,
    const cudnnTensorDescriptor_t a_desc, const void *a,
    const void *beta, const cudnnTensorDescriptor_t c_desc, void *c);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnScaleTensor(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t y_desc, void *y,
    const void *alpha);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensor(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t y_desc, void *y,
    const void *value);
/* Legacy transform subset: rank-4 and rank-5 FP32/FP16/BF16 tensors with
 * matching dimensions and data type. Source/destination strides may differ,
 * but their device-memory ranges must not overlap. Scaling parameters are
 * host floats. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformTensor(
    cudnnHandle_t handle, const void *alpha,
    const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta,
    const cudnnTensorDescriptor_t yDesc, void *y);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformFilter(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t transform_desc,
    const void *alpha, const cudnnFilterDescriptor_t src_desc,
    const void *src_data, const void *beta,
    const cudnnFilterDescriptor_t dest_desc, void *dest_data);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t *transform_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t transform_desc, const uint32_t nb_dims,
    const cudnnTensorFormat_t dest_format, const int32_t pad_before[],
    const int32_t pad_after[], const uint32_t fold[],
    const cudnnFoldingDirection_t direction);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t transform_desc,
    uint32_t nb_dims_requested, cudnnTensorFormat_t *dest_format,
    int32_t pad_before[], int32_t pad_after[], uint32_t fold[],
    cudnnFoldingDirection_t *direction);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t transform_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnInitTransformDest(
    const cudnnTensorTransformDescriptor_t transform_desc,
    const cudnnTensorDescriptor_t src_desc,
    cudnnTensorDescriptor_t dest_desc, size_t *dest_size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformTensorEx(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t transform_desc,
    const void *alpha, const cudnnTensorDescriptor_t src_desc,
    const void *src_data, const void *beta,
    const cudnnTensorDescriptor_t dest_desc, void *dest_data);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnAddTensor(
    cudnnHandle_t handle, const void *alpha,
    const cudnnTensorDescriptor_t a_desc, const void *a,
    const void *beta, const cudnnTensorDescriptor_t c_desc, void *c);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnScaleTensor(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t y_desc, void *y,
    const void *alpha);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensor(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t y_desc, void *y,
    const void *value);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetTensorNdDescriptor(
    const cudnnTensorDescriptor_t tensor_desc, int capacity,
    cudnnDataType_t *data_type, int *rank, int dimensions[], int strides[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetTensorSizeInBytes(
    const cudnnTensorDescriptor_t tensor_desc, size_t *size);

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateOpTensorDescriptor(
    cudnnOpTensorDescriptor_t *op_tensor_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyOpTensorDescriptor(
    cudnnOpTensorDescriptor_t op_tensor_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetOpTensorDescriptor(
    cudnnOpTensorDescriptor_t op_tensor_desc, cudnnOpTensorOp_t op,
    cudnnDataType_t compute_type, cudnnNanPropagation_t nan_propagation);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetOpTensorDescriptor(
    const cudnnOpTensorDescriptor_t op_tensor_desc, cudnnOpTensorOp_t *op,
    cudnnDataType_t *compute_type, cudnnNanPropagation_t *nan_propagation);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnOpTensor(
    cudnnHandle_t handle, const cudnnOpTensorDescriptor_t op_tensor_desc,
    const void *alpha1, const cudnnTensorDescriptor_t a_desc, const void *a,
    const void *alpha2, const cudnnTensorDescriptor_t b_desc, const void *b,
    const void *beta, const cudnnTensorDescriptor_t c_desc, void *c);

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDeriveBNTensorDescriptor(
    cudnnTensorDescriptor_t derived, const cudnnTensorDescriptor_t x_desc,
    cudnnBatchNormMode_t mode);
/* Legacy normalization descriptor derivation supports rank 4/5 with group
 * count 1. Per-activation retains spatial dimensions; per-channel collapses
 * them to singleton dimensions. HALF parameters are promoted to FLOAT. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDeriveNormTensorDescriptor(
    cudnnTensorDescriptor_t derived_scale_bias_desc,
    cudnnTensorDescriptor_t derived_mean_var_desc,
    const cudnnTensorDescriptor_t x_desc, cudnnNormMode_t mode,
    int group_count);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardInference(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void *alpha,
    const void *beta, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t y_desc, void *y,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, const void *mean, const void *variance, double epsilon);

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardTraining(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void *alpha,
    const void *beta, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t y_desc, void *y,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, double average_factor, void *running_mean,
    void *running_variance, double epsilon, void *saved_mean, void *saved_inverse);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationBackward(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void *alpha_data,
    const void *beta_data, const void *alpha_parameter, const void *beta_parameter,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnTensorDescriptor_t dx_desc, void *dx,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale, void *dscale,
    void *dbias, double epsilon, const void *saved_mean, const void *saved_inverse);

/* Legacy Ex BatchNorm currently supports BN-only FP32, FP16 and BF16 rank-4
 * and rank-5 tensors through the same kernels as the non-Ex training and
 * backward APIs. The other ops modes return CUDNN_STATUS_NOT_SUPPORTED. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bn_ops,
    const cudnnTensorDescriptor_t x_desc, const cudnnTensorDescriptor_t z_desc,
    const cudnnTensorDescriptor_t y_desc,
    const cudnnTensorDescriptor_t parameter_desc,
    const cudnnActivationDescriptor_t activation_desc, size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetBatchNormalizationBackwardExWorkspaceSize(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bn_ops,
    const cudnnTensorDescriptor_t x_desc, const cudnnTensorDescriptor_t y_desc,
    const cudnnTensorDescriptor_t dy_desc, const cudnnTensorDescriptor_t dz_desc,
    const cudnnTensorDescriptor_t dx_desc,
    const cudnnTensorDescriptor_t parameter_desc,
    const cudnnActivationDescriptor_t activation_desc, size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bn_ops,
    const cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t x_desc, size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationForwardTrainingEx(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bn_ops,
    const void *alpha, const void *beta, const cudnnTensorDescriptor_t x_desc,
    const void *x_data, const cudnnTensorDescriptor_t z_desc, const void *z_data,
    const cudnnTensorDescriptor_t y_desc, void *y_data,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, double average_factor, void *running_mean,
    void *running_variance, double epsilon, void *saved_mean,
    void *saved_inverse, cudnnActivationDescriptor_t activation_desc,
    void *workspace, size_t workspace_size_in_bytes, void *reserve_space,
    size_t reserve_space_size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBatchNormalizationBackwardEx(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bn_ops,
    const void *alpha_data, const void *beta_data,
    const void *alpha_parameter, const void *beta_parameter,
    const cudnnTensorDescriptor_t x_desc, const void *x_data,
    const cudnnTensorDescriptor_t y_desc, const void *y_data,
    const cudnnTensorDescriptor_t dy_desc, const void *dy_data,
    const cudnnTensorDescriptor_t dz_desc, void *dz_data,
    const cudnnTensorDescriptor_t dx_desc, void *dx_data,
    const cudnnTensorDescriptor_t parameter_desc, const void *scale,
    const void *bias, void *dscale, void *dbias, double epsilon,
    const void *saved_mean, const void *saved_inverse,
    cudnnActivationDescriptor_t activation_desc, void *workspace,
    size_t workspace_size_in_bytes, void *reserve_space,
    size_t reserve_space_size_in_bytes);

/* Deprecated cuDNN 9.28.1 FusedOps plan and parameter-pack API. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateFusedOpsConstParamPack(
    cudnnFusedOpsConstParamPack_t *constPack, cudnnFusedOps_t ops);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyFusedOpsConstParamPack(cudnnFusedOpsConstParamPack_t constPack);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetFusedOpsConstParamPackAttribute(
    cudnnFusedOpsConstParamPack_t constPack,
    cudnnFusedOpsConstParamLabel_t paramLabel, const void *param);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetFusedOpsConstParamPackAttribute(
    const cudnnFusedOpsConstParamPack_t constPack,
    cudnnFusedOpsConstParamLabel_t paramLabel, void *param, int *isNULL);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateFusedOpsPlan(cudnnFusedOpsPlan_t *plan, cudnnFusedOps_t ops);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyFusedOpsPlan(cudnnFusedOpsPlan_t plan);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnMakeFusedOpsPlan(cudnnHandle_t handle, cudnnFusedOpsPlan_t plan,
                      const cudnnFusedOpsConstParamPack_t constPack,
                      size_t *workspaceSizeInBytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateFusedOpsVariantParamPack(
    cudnnFusedOpsVariantParamPack_t *varPack, cudnnFusedOps_t ops);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyFusedOpsVariantParamPack(
    cudnnFusedOpsVariantParamPack_t varPack);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetFusedOpsVariantParamPackAttribute(
    cudnnFusedOpsVariantParamPack_t varPack,
    cudnnFusedOpsVariantParamLabel_t paramLabel, void *ptr);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetFusedOpsVariantParamPackAttribute(
    const cudnnFusedOpsVariantParamPack_t varPack,
    cudnnFusedOpsVariantParamLabel_t paramLabel, void *ptr);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnFusedOpsExecute(cudnnHandle_t handle, const cudnnFusedOpsPlan_t plan,
                     cudnnFusedOpsVariantParamPack_t varPack);

/* Legacy Normalization currently maps only the standard, normalization-only
 * FP32 rank-4 and rank-5 configurations to the verified BatchNorm kernels.
 * Parameter and mean/variance descriptors must have identical dimensions and
 * strides. */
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
    int group_count);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetNormalizationForwardTrainingWorkspaceSize(
    cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t norm_ops,
    cudnnNormAlgo_t algo, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t z_desc,
    const cudnnTensorDescriptor_t y_desc,
    const cudnnTensorDescriptor_t scale_bias_desc,
    const cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t mean_var_desc, size_t *size_in_bytes,
    int group_count);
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
    int group_count);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetNormalizationTrainingReserveSpaceSize(
    cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t norm_ops,
    cudnnNormAlgo_t algo,
    const cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t x_desc, size_t *size_in_bytes,
    int group_count);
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
    size_t reserve_space_size_in_bytes, int group_count);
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
    size_t reserve_space_size_in_bytes, int group_count);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateActivationDescriptor(cudnnActivationDescriptor_t *activation_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyActivationDescriptor(cudnnActivationDescriptor_t activation_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetActivationDescriptor(cudnnActivationDescriptor_t activation_desc,
                             cudnnActivationMode_t mode,
                             cudnnNanPropagation_t relu_nan_opt, double coef);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetActivationDescriptor(
    const cudnnActivationDescriptor_t activation_desc,
    cudnnActivationMode_t *mode, cudnnNanPropagation_t *relu_nan_opt,
    double *coef);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t activation_desc,
                                      double swish_beta);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t activation_desc,
                                      double *swish_beta);
/* Legacy dropout supports FP32 rank-4/5 tensors with independent strides. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateDropoutDescriptor(cudnnDropoutDescriptor_t *dropout_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyDropoutDescriptor(cudnnDropoutDescriptor_t dropout_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetDropoutDescriptor(cudnnDropoutDescriptor_t dropout_desc,
                          cudnnHandle_t handle, float dropout, void *states,
                          size_t state_size_in_bytes,
                          unsigned long long seed);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetDropoutDescriptor(cudnnDropoutDescriptor_t dropout_desc,
                          cudnnHandle_t handle, float *dropout, void **states,
                          unsigned long long *seed);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRestoreDropoutDescriptor(cudnnDropoutDescriptor_t dropout_desc,
                              cudnnHandle_t handle, float dropout,
                              void *states, size_t state_size_in_bytes,
                              unsigned long long seed);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDropoutGetStatesSize(cudnnHandle_t handle, size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDropoutGetReserveSpaceSize(cudnnTensorDescriptor_t x_desc,
                                size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDropoutForward(cudnnHandle_t handle,
                    const cudnnDropoutDescriptor_t dropout_desc,
                    const cudnnTensorDescriptor_t x_desc, const void *x,
                    const cudnnTensorDescriptor_t y_desc, void *y,
                    void *reserve_space, size_t reserve_space_size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDropoutBackward(cudnnHandle_t handle,
                     const cudnnDropoutDescriptor_t dropout_desc,
                     const cudnnTensorDescriptor_t dy_desc, const void *dy,
                     const cudnnTensorDescriptor_t dx_desc, void *dx,
                     void *reserve_space,
                     size_t reserve_space_size_in_bytes);
/* The NVK legacy activation path accepts FP32, FP16 and BF16 rank-4 tensors.
 * It computes and blends alpha/beta in FP32, then rounds to the tensor type. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnActivationForward(cudnnHandle_t handle,
                       cudnnActivationDescriptor_t activation_desc,
                       const void *alpha,
                       const cudnnTensorDescriptor_t x_desc, const void *x,
                       const void *beta,
                       const cudnnTensorDescriptor_t y_desc, void *y);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnActivationBackward(
    cudnnHandle_t handle, cudnnActivationDescriptor_t activation_desc,
    const void *alpha, const cudnnTensorDescriptor_t y_desc, const void *y,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnTensorDescriptor_t x_desc, const void *x, const void *beta,
    const cudnnTensorDescriptor_t dx_desc, void *dx);

/* Legacy cross-channel LRN (cuDNN 9.28.1 ABI). The NVK implementation
 * currently accepts FP32 rank-4 descriptors with independent strides. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateLRNDescriptor(cudnnLRNDescriptor_t *norm_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetLRNDescriptor(cudnnLRNDescriptor_t norm_desc, unsigned lrn_n,
                      double lrn_alpha, double lrn_beta, double lrn_k);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetLRNDescriptor(cudnnLRNDescriptor_t norm_desc, unsigned *lrn_n,
                      double *lrn_alpha, double *lrn_beta, double *lrn_k);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyLRNDescriptor(cudnnLRNDescriptor_t norm_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnLRNCrossChannelForward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    cudnnLRNMode_t lrn_mode, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x, const void *beta,
    const cudnnTensorDescriptor_t y_desc, void *y);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnLRNCrossChannelBackward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    cudnnLRNMode_t lrn_mode, const void *alpha,
    const cudnnTensorDescriptor_t y_desc, const void *y,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnTensorDescriptor_t x_desc, const void *x, const void *beta,
    const cudnnTensorDescriptor_t dx_desc, void *dx);

/* Legacy divisive normalization (cuDNN 9.28.1 ABI). */
typedef enum {
  CUDNN_DIVNORM_PRECOMPUTED_MEANS = 0
} cudnnDivNormMode_t;

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDivisiveNormalizationForward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    cudnnDivNormMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x, const void *means,
    void *temp, void *temp2, const void *beta,
    const cudnnTensorDescriptor_t y_desc, void *y);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDivisiveNormalizationBackward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    cudnnDivNormMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x, const void *means,
    const void *dy, void *temp, void *temp2, const void *beta,
    const cudnnTensorDescriptor_t dx_means_desc, void *dx, void *d_means);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreatePoolingDescriptor(cudnnPoolingDescriptor_t *pooling_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyPoolingDescriptor(cudnnPoolingDescriptor_t pooling_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetPooling2dDescriptor(cudnnPoolingDescriptor_t pooling_desc,
                             cudnnPoolingMode_t mode,
                             cudnnNanPropagation_t maxpooling_nan_opt,
                             int window_height, int window_width,
                             int vertical_padding, int horizontal_padding,
                             int vertical_stride, int horizontal_stride);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetPooling2dDescriptor(
    const cudnnPoolingDescriptor_t pooling_desc, cudnnPoolingMode_t *mode,
    cudnnNanPropagation_t *maxpooling_nan_opt, int *window_height,
    int *window_width, int *vertical_padding, int *horizontal_padding,
    int *vertical_stride, int *horizontal_stride);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetPoolingNdDescriptor(
    cudnnPoolingDescriptor_t pooling_desc, cudnnPoolingMode_t mode,
    cudnnNanPropagation_t nan, int spatial_rank,
    const int window[], const int padding[], const int strides[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetPoolingNdDescriptor(
    const cudnnPoolingDescriptor_t pooling_desc, int capacity,
    cudnnPoolingMode_t *mode, cudnnNanPropagation_t *nan, int *spatial_rank,
    int window[], int padding[], int strides[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetPoolingNdForwardOutputDim(
    const cudnnPoolingDescriptor_t pooling_desc,
    const cudnnTensorDescriptor_t input_desc, int rank, int output_dimensions[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetPooling2dForwardOutputDim(
    const cudnnPoolingDescriptor_t pooling_desc,
    const cudnnTensorDescriptor_t input_tensor_desc, int *n, int *c, int *h,
    int *w);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnPoolingForward(cudnnHandle_t handle,
                    const cudnnPoolingDescriptor_t pooling_desc,
                    const void *alpha,
                    const cudnnTensorDescriptor_t x_desc, const void *x,
                    const void *beta,
                    const cudnnTensorDescriptor_t y_desc, void *y);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnPoolingBackward(cudnnHandle_t handle,
                     const cudnnPoolingDescriptor_t pooling_desc,
                     const void *alpha,
                     const cudnnTensorDescriptor_t y_desc, const void *y,
                     const cudnnTensorDescriptor_t dy_desc, const void *dy,
                     const cudnnTensorDescriptor_t x_desc, const void *x,
                     const void *beta,
                     const cudnnTensorDescriptor_t dx_desc, void *dx);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t *reduce_tensor_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t reduce_tensor_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t reduce_tensor_desc,
    cudnnReduceTensorOp_t reduce_tensor_op,
    cudnnDataType_t reduce_tensor_compute_type,
    cudnnNanPropagation_t reduce_tensor_nan_opt,
    cudnnReduceTensorIndices_t reduce_tensor_indices,
    cudnnIndicesType_t reduce_tensor_indices_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetReduceTensorDescriptor(
    const cudnnReduceTensorDescriptor_t reduce_tensor_desc,
    cudnnReduceTensorOp_t *reduce_tensor_op,
    cudnnDataType_t *reduce_tensor_compute_type,
    cudnnNanPropagation_t *reduce_tensor_nan_opt,
    cudnnReduceTensorIndices_t *reduce_tensor_indices,
    cudnnIndicesType_t *reduce_tensor_indices_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetReductionWorkspaceSize(
    cudnnHandle_t handle,
    const cudnnReduceTensorDescriptor_t reduce_desc,
    const cudnnTensorDescriptor_t a_desc,
    const cudnnTensorDescriptor_t c_desc, size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetReductionIndicesSize(
    cudnnHandle_t handle,
    const cudnnReduceTensorDescriptor_t reduce_desc,
    const cudnnTensorDescriptor_t a_desc,
    const cudnnTensorDescriptor_t c_desc, size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnReduceTensor(
    cudnnHandle_t handle,
    const cudnnReduceTensorDescriptor_t reduce_tensor_desc,
    void *indices, size_t indices_size_in_bytes, void *workspace,
    size_t workspace_size_in_bytes, const void *alpha,
    const cudnnTensorDescriptor_t a_desc, const void *a, const void *beta,
    const cudnnTensorDescriptor_t c_desc, void *c);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateFilterDescriptor(cudnnFilterDescriptor_t *filter_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyFilterDescriptor(cudnnFilterDescriptor_t filter_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetFilter4dDescriptor(
    cudnnFilterDescriptor_t filter_desc, cudnnDataType_t data_type,
    cudnnTensorFormat_t format, int k, int c, int h, int w);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFilter4dDescriptor(
    const cudnnFilterDescriptor_t filter_desc, cudnnDataType_t *data_type,
    cudnnTensorFormat_t *format, int *k, int *c, int *h, int *w);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetFilterNdDescriptor(
    cudnnFilterDescriptor_t filter_desc, cudnnDataType_t data_type,
    cudnnTensorFormat_t format, int rank, const int dimensions[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFilterNdDescriptor(
    const cudnnFilterDescriptor_t filter_desc, int requested_rank,
    cudnnDataType_t *data_type, cudnnTensorFormat_t *format,
    int *rank, int dimensions[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFilterSizeInBytes(
    const cudnnFilterDescriptor_t filter_desc, size_t *bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnReorderFilterAndBias(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t filter_desc,
    cudnnReorderType_t reorder_type, const void *filter_data,
    void *reordered_filter_data, int reorder_bias, const void *bias_data,
    void *reordered_bias_data);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateConvolutionDescriptor(cudnnConvolutionDescriptor_t *conv_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyConvolutionDescriptor(cudnnConvolutionDescriptor_t conv_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolution2dDescriptor(
    cudnnConvolutionDescriptor_t conv_desc, int pad_h, int pad_w, int stride_h,
    int stride_w, int dilation_h, int dilation_w, cudnnConvolutionMode_t mode,
    cudnnDataType_t compute_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolution2dDescriptor(
    const cudnnConvolutionDescriptor_t conv_desc, int *pad_h, int *pad_w,
    int *stride_h, int *stride_w, int *dilation_h, int *dilation_w,
    cudnnConvolutionMode_t *mode, cudnnDataType_t *compute_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionNdDescriptor(
    cudnnConvolutionDescriptor_t conv_desc, int rank, const int padding[],
    const int stride[], const int dilation[], cudnnConvolutionMode_t mode,
    cudnnDataType_t compute_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionNdDescriptor(
    const cudnnConvolutionDescriptor_t conv_desc, int requested_rank, int *rank,
    int padding[], int stride[], int dilation[], cudnnConvolutionMode_t *mode,
    cudnnDataType_t *compute_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t conv_desc, int group_count);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t conv_desc, int *group_count);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionReorderType(
    cudnnConvolutionDescriptor_t conv_desc, cudnnReorderType_t reorder_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionReorderType(
    cudnnConvolutionDescriptor_t conv_desc, cudnnReorderType_t *reorder_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetConvolutionMathType(
    cudnnConvolutionDescriptor_t conv_desc, cudnnMathType_t math_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionMathType(
    cudnnConvolutionDescriptor_t conv_desc, cudnnMathType_t *math_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolution2dForwardOutputDim(
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t input_desc,
    const cudnnFilterDescriptor_t filter_desc, int *n, int *c, int *h, int *w);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionNdForwardOutputDim(
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t input_desc,
    const cudnnFilterDescriptor_t filter_desc, int rank, int dimensions[]);
/* Legacy FP32 rank-4 NCHW im2col subset. col_buffer is a packed
 * (N*OH*OW) x (C*FH*FW) row-major matrix. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnIm2Col(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const void *x, const cudnnFilterDescriptor_t w_desc,
    const cudnnConvolutionDescriptor_t conv_desc, void *col_buffer);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardWorkspaceSize(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnFilterDescriptor_t w_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t y_desc, cudnnConvolutionFwdAlgo_t algo,
    size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardAlgorithmMaxCount(
    cudnnHandle_t handle, int *count);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionForwardAlgorithm_v7(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnFilterDescriptor_t w_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t y_desc, int requested_count,
    int *returned_count, cudnnConvolutionFwdAlgoPerf_t results[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionForwardAlgorithm(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnFilterDescriptor_t w_desc, const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t y_desc, int requested_count,
    int *returned_count, cudnnConvolutionFwdAlgoPerf_t results[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionForwardAlgorithmEx(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t y_desc, void *y, int requested_count,
    int *returned_count, cudnnConvolutionFwdAlgoPerf_t results[],
    void *workspace, size_t workspace_size);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnConvolutionForward(cudnnHandle_t handle, const void *alpha,
                        const cudnnTensorDescriptor_t x_desc, const void *x,
                        const cudnnFilterDescriptor_t w_desc, const void *w,
                        const cudnnConvolutionDescriptor_t conv_desc,
                        cudnnConvolutionFwdAlgo_t algo, void *workspace,
                        size_t workspace_size_in_bytes, const void *beta,
                        const cudnnTensorDescriptor_t y_desc, void *y);
/* This legacy fused path currently supports FP32 rank-4, IMPLICIT_GEMM,
 * ReLU with NOT_PROPAGATE_NAN; z and y may be the same device buffer. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionBiasActivationForward(
    cudnnHandle_t handle, const void *alpha1,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionFwdAlgo_t algo, void *workspace,
    size_t workspace_size_in_bytes, const void *alpha2,
    const cudnnTensorDescriptor_t z_desc, const void *z,
    const cudnnTensorDescriptor_t bias_desc, const void *bias,
    const cudnnActivationDescriptor_t activation_desc,
    const cudnnTensorDescriptor_t y_desc, void *y);

/* Official cuDNN 9.28.1 softmax selectors. */
typedef enum {
  CUDNN_SOFTMAX_FAST = 0,
  CUDNN_SOFTMAX_ACCURATE = 1,
  CUDNN_SOFTMAX_LOG = 2
} cudnnSoftmaxAlgorithm_t;

typedef enum {
  CUDNN_SOFTMAX_MODE_INSTANCE = 0,
  CUDNN_SOFTMAX_MODE_CHANNEL = 1
} cudnnSoftmaxMode_t;

/* The NVK legacy softmax path supports FP32, FP16 and BF16 rank-4 tensors.
 * Reduction, scaling and alpha/beta accumulation use FP32 arithmetic. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSoftmaxForward(
    cudnnHandle_t handle, cudnnSoftmaxAlgorithm_t algo,
    cudnnSoftmaxMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x, const void *beta,
    const cudnnTensorDescriptor_t y_desc, void *y);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSoftmaxBackward(
    cudnnHandle_t handle, cudnnSoftmaxAlgorithm_t algo,
    cudnnSoftmaxMode_t mode, const void *alpha,
    const cudnnTensorDescriptor_t y_desc, const void *y,
    const cudnnTensorDescriptor_t dy_desc, const void *dy, const void *beta,
    const cudnnTensorDescriptor_t dx_desc, void *dx);

/* Official cuDNN 9.28.1 convolution backward algorithm values. This subset
 * currently implements only the deterministic ALGO_1 variants. */
typedef enum {
  CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 = 0,
  CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 = 1,
  CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT = 2,
  CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3 = 3,
  CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD = 4,
  CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED = 5,
  CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING = 6,
  CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT = 7
} cudnnConvolutionBwdFilterAlgo_t;

typedef enum {
  CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 = 0,
  CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 = 1,
  CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT = 2,
  CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING = 3,
  CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD = 4,
  CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED = 5,
  CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT = 6
} cudnnConvolutionBwdDataAlgo_t;

typedef struct cudnnConvolutionBwdDataAlgoPerfStruct {
  cudnnConvolutionBwdDataAlgo_t algo;
  cudnnStatus_t status;
  float time;
  size_t memory;
  cudnnDeterminism_t determinism;
  cudnnMathType_t mathType;
  int reserved[3];
} cudnnConvolutionBwdDataAlgoPerf_t;

typedef struct cudnnConvolutionBwdFilterAlgoPerfStruct {
  cudnnConvolutionBwdFilterAlgo_t algo;
  cudnnStatus_t status;
  float time;
  size_t memory;
  cudnnDeterminism_t determinism;
  cudnnMathType_t mathType;
  int reserved[3];
} cudnnConvolutionBwdFilterAlgoPerf_t;

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetConvolutionBackwardDataAlgorithmMaxCount(cudnnHandle_t handle, int *count);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardDataAlgorithm_v7(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t w_desc,
    const cudnnTensorDescriptor_t dy_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t dx_desc, int requested_count,
    int *returned_count, cudnnConvolutionBwdDataAlgoPerf_t results[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(cudnnHandle_t handle, int *count);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetConvolutionBackwardFilterAlgorithm_v7(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t dy_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnFilterDescriptor_t dw_desc, int requested_count,
    int *returned_count, cudnnConvolutionBwdFilterAlgoPerf_t results[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardDataAlgorithm(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t w_desc,
    const cudnnTensorDescriptor_t dy_desc, const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t dx_desc, int requested_count,
    int *returned_count, cudnnConvolutionBwdDataAlgoPerf_t results[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardDataAlgorithmEx(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t dx_desc, void *dx, int requested_count,
    int *returned_count, cudnnConvolutionBwdDataAlgoPerf_t results[],
    void *workspace, size_t workspace_size);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardFilterAlgorithm(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t dy_desc, const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnFilterDescriptor_t dw_desc, int requested_count,
    int *returned_count, cudnnConvolutionBwdFilterAlgoPerf_t results[]);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFindConvolutionBackwardFilterAlgorithmEx(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnFilterDescriptor_t dw_desc, void *dw, int requested_count,
    int *returned_count, cudnnConvolutionBwdFilterAlgoPerf_t results[],
    void *workspace, size_t workspace_size);

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetConvolutionBackwardDataWorkspaceSize(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t w_desc,
    const cudnnTensorDescriptor_t dy_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t dx_desc,
    cudnnConvolutionBwdDataAlgo_t algo, size_t *size_in_bytes);
/* Legacy cuDNN folding helper. This compatibility implementation currently
 * computes FP32 rank-4 convolution descriptors for unit-dilation
 * cross-correlation. transform_format selects the folded filter, diff and
 * gradient layouts; the final gradient transform restores grad_desc's layout.
 */
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFoldedConvBackwardDataDescriptors(
    const cudnnHandle_t handle, const cudnnFilterDescriptor_t filter_desc,
    const cudnnTensorDescriptor_t diff_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnTensorDescriptor_t grad_desc,
    const cudnnTensorFormat_t transform_format,
    cudnnFilterDescriptor_t folded_filter_desc,
    cudnnTensorDescriptor_t padded_diff_desc,
    cudnnConvolutionDescriptor_t folded_conv_desc,
    cudnnTensorDescriptor_t folded_grad_desc,
    cudnnTensorTransformDescriptor_t filter_fold_transform_desc,
    cudnnTensorTransformDescriptor_t diff_pad_transform_desc,
    cudnnTensorTransformDescriptor_t grad_fold_transform_desc,
    cudnnTensorTransformDescriptor_t grad_unfold_transform_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionBackwardData(
    cudnnHandle_t handle, const void *alpha,
    const cudnnFilterDescriptor_t w_desc, const void *w,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionBwdDataAlgo_t algo, void *workspace,
    size_t workspace_size_in_bytes, const void *beta,
    const cudnnTensorDescriptor_t dx_desc, void *dx);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetConvolutionBackwardFilterWorkspaceSize(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const cudnnTensorDescriptor_t dy_desc,
    const cudnnConvolutionDescriptor_t conv_desc,
    const cudnnFilterDescriptor_t dw_desc,
    cudnnConvolutionBwdFilterAlgo_t algo, size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionBackwardFilter(
    cudnnHandle_t handle, const void *alpha,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnConvolutionDescriptor_t conv_desc,
    cudnnConvolutionBwdFilterAlgo_t algo, void *workspace,
    size_t workspace_size_in_bytes, const void *beta,
    const cudnnFilterDescriptor_t dw_desc, void *dw);
CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnConvolutionBackwardBias(
    cudnnHandle_t handle, const void *alpha, const cudnnTensorDescriptor_t dy_desc,
    const void *dy, const void *beta, const cudnnTensorDescriptor_t db_desc, void *db);

/* cuDNN 9.28.1 CTC loss descriptor and time-major FP32 execution ABI. */
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateCTCLossDescriptor(cudnnCTCLossDescriptor_t *ctc_loss_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyCTCLossDescriptor(cudnnCTCLossDescriptor_t ctc_loss_desc);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetCTCLossDescriptor(cudnnCTCLossDescriptor_t ctc_loss_desc,
                          cudnnDataType_t compute_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetCTCLossDescriptorEx(cudnnCTCLossDescriptor_t ctc_loss_desc,
                             cudnnDataType_t compute_type,
                             cudnnLossNormalizationMode_t normalization,
                             cudnnNanPropagation_t gradient_mode);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetCTCLossDescriptor_v8(cudnnCTCLossDescriptor_t ctc_loss_desc,
                              cudnnDataType_t compute_type,
                              cudnnLossNormalizationMode_t normalization,
                              cudnnNanPropagation_t gradient_mode,
                              int max_label_length);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetCTCLossDescriptor_v9(cudnnCTCLossDescriptor_t ctc_loss_desc,
                              cudnnDataType_t compute_type,
                              cudnnLossNormalizationMode_t normalization,
                              cudnnCTCGradMode_t gradient_mode,
                              int max_label_length);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossDescriptor(cudnnCTCLossDescriptor_t ctc_loss_desc,
                          cudnnDataType_t *compute_type);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossDescriptorEx(cudnnCTCLossDescriptor_t ctc_loss_desc,
                             cudnnDataType_t *compute_type,
                             cudnnLossNormalizationMode_t *normalization,
                             cudnnNanPropagation_t *gradient_mode);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossDescriptor_v8(cudnnCTCLossDescriptor_t ctc_loss_desc,
                              cudnnDataType_t *compute_type,
                              cudnnLossNormalizationMode_t *normalization,
                              cudnnNanPropagation_t *gradient_mode,
                              int *max_label_length);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossDescriptor_v9(cudnnCTCLossDescriptor_t ctc_loss_desc,
                              cudnnDataType_t *compute_type,
                              cudnnLossNormalizationMode_t *normalization,
                              cudnnCTCGradMode_t *gradient_mode,
                              int *max_label_length);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossWorkspaceSize(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t probs_desc,
    const cudnnTensorDescriptor_t gradients_desc, const int *labels,
    const int *label_lengths, const int *input_lengths,
    cudnnCTCLossAlgo_t algo, cudnnCTCLossDescriptor_t ctc_loss_desc,
    size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossWorkspaceSize_v8(
    cudnnHandle_t handle, cudnnCTCLossAlgo_t algo,
    cudnnCTCLossDescriptor_t ctc_loss_desc,
    const cudnnTensorDescriptor_t probs_desc,
    const cudnnTensorDescriptor_t gradients_desc, size_t *size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCTCLoss(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t probs_desc,
    const void *probs, const int host_labels[],
    const int host_label_lengths[], const int host_input_lengths[],
    void *costs, const cudnnTensorDescriptor_t gradients_desc,
    void *gradients, cudnnCTCLossAlgo_t algo,
    cudnnCTCLossDescriptor_t ctc_loss_desc, void *workspace,
    size_t workspace_size_in_bytes);
CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCTCLoss_v8(
    cudnnHandle_t handle, cudnnCTCLossAlgo_t algo,
    cudnnCTCLossDescriptor_t ctc_loss_desc,
    const cudnnTensorDescriptor_t probs_desc, const void *probs,
    const int labels[], const int label_lengths[], const int input_lengths[],
    void *costs, const cudnnTensorDescriptor_t gradients_desc,
    void *gradients, size_t workspace_size_in_bytes, void *workspace);

/* Match the cuDNN 9 master header's direct component includes. */
#include "cudnn_graph.h"
#include "cudnn_subquadratic_ops.h"
#include "cudnn_gnn_ops.h"

#ifdef __cplusplus
}
#endif
#endif
