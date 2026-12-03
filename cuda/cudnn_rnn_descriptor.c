#include "include/cudnn.h"
#include "cudnn_api_lock.h"

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct cudnnRNNDataStruct {
  bool configured;
  cudnnDataType_t data_type;
  cudnnRNNDataLayout_t layout;
  int max_seq_length;
  int batch_size;
  int vector_size;
  int *sequence_lengths;
  size_t padding_fill_size;
  bool has_padding_fill;
  uint8_t padding_fill[sizeof(double)];
  struct cudnnRNNDataStruct *next;
};

struct cudnnRNNStruct {
  bool configured;
  cudnnRNNAlgo_t algo;
  cudnnRNNMode_t cell_mode;
  cudnnRNNBiasMode_t bias_mode;
  cudnnDirectionMode_t direction_mode;
  cudnnRNNInputMode_t input_mode;
  cudnnDataType_t data_type;
  cudnnDataType_t math_precision;
  cudnnMathType_t math_type;
  int32_t input_size;
  int32_t hidden_size;
  int32_t projection_size;
  int32_t num_layers;
  cudnnDropoutDescriptor_t dropout_desc;
  uint32_t aux_flags;
  cudnnRNNClipMode_t clip_mode;
  cudnnNanPropagation_t clip_nan_option;
  double left_clip;
  double right_clip;
  struct cudnnRNNStruct *next;
};

static pthread_mutex_t g_rnn_descriptor_lock = PTHREAD_MUTEX_INITIALIZER;
static cudnnRNNDataDescriptor_t g_rnn_data_descriptors;
static cudnnRNNDescriptor_t g_rnn_descriptors;

static cudnnRNNDataDescriptor_t
find_rnn_data_descriptor(cudnnRNNDataDescriptor_t candidate) {
  for (cudnnRNNDataDescriptor_t descriptor = g_rnn_data_descriptors;
       descriptor; descriptor = descriptor->next) {
    if (descriptor == candidate)
      return descriptor;
  }
  return NULL;
}

static cudnnRNNDescriptor_t find_rnn_descriptor(cudnnRNNDescriptor_t candidate) {
  for (cudnnRNNDescriptor_t descriptor = g_rnn_descriptors; descriptor;
       descriptor = descriptor->next) {
    if (descriptor == candidate)
      return descriptor;
  }
  return NULL;
}

static size_t rnn_data_type_size(cudnnDataType_t data_type) {
  switch (data_type) {
  case CUDNN_DATA_HALF:
    return sizeof(uint16_t);
  case CUDNN_DATA_FLOAT:
    return sizeof(float);
  case CUDNN_DATA_DOUBLE:
    return sizeof(double);
  default:
    return 0;
  }
}

static bool valid_rnn_enum_values(cudnnRNNAlgo_t algo,
                                 cudnnRNNMode_t cell_mode,
                                 cudnnRNNBiasMode_t bias_mode,
                                 cudnnDirectionMode_t direction_mode,
                                 cudnnRNNInputMode_t input_mode) {
  return algo >= CUDNN_RNN_ALGO_STANDARD && algo < CUDNN_RNN_ALGO_COUNT &&
         cell_mode >= CUDNN_RNN_RELU && cell_mode <= CUDNN_GRU &&
         bias_mode >= CUDNN_RNN_NO_BIAS &&
         bias_mode <= CUDNN_RNN_SINGLE_REC_BIAS &&
         direction_mode >= CUDNN_UNIDIRECTIONAL &&
         direction_mode <= CUDNN_BIDIRECTIONAL &&
         input_mode >= CUDNN_LINEAR_INPUT && input_mode <= CUDNN_SKIP_INPUT;
}

static bool valid_clip_mode(cudnnRNNClipMode_t clip_mode) {
  return clip_mode == CUDNN_RNN_CLIP_NONE ||
         clip_mode == CUDNN_RNN_CLIP_MINMAX;
}

static bool valid_nan_option(cudnnNanPropagation_t nan_option) {
  return nan_option == CUDNN_NOT_PROPAGATE_NAN ||
         nan_option == CUDNN_PROPAGATE_NAN;
}

static bool valid_clip_range(double left_clip, double right_clip) {
  return !isnan(left_clip) && !isnan(right_clip) && left_clip <= right_clip;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateRNNDataDescriptor(cudnnRNNDataDescriptor_t *descriptor_out) {
  NVK_CUDNN_API_GUARD();
  if (!descriptor_out)
    return CUDNN_STATUS_BAD_PARAM;
  *descriptor_out = NULL;

  cudnnRNNDataDescriptor_t descriptor = calloc(1, sizeof(*descriptor));
  if (!descriptor)
    return CUDNN_STATUS_ALLOC_FAILED;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  descriptor->next = g_rnn_data_descriptors;
  g_rnn_data_descriptors = descriptor;
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  *descriptor_out = descriptor;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyRNNDataDescriptor(cudnnRNNDataDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_SUCCESS;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDataDescriptor_t descriptor = find_rnn_data_descriptor(candidate);
  if (!descriptor) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  cudnnRNNDataDescriptor_t *link = &g_rnn_data_descriptors;
  while (*link && *link != descriptor)
    link = &(*link)->next;
  *link = descriptor->next;
  free(descriptor->sequence_lengths);
  free(descriptor);
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetRNNDataDescriptor(cudnnRNNDataDescriptor_t candidate,
                          cudnnDataType_t data_type,
                          cudnnRNNDataLayout_t layout, int max_seq_length,
                          int batch_size, int vector_size,
                          const int sequence_lengths[], void *padding_fill) {
  NVK_CUDNN_API_GUARD();
  if (!candidate || max_seq_length <= 0 || batch_size <= 0 || vector_size <= 0 ||
      !sequence_lengths)
    return CUDNN_STATUS_BAD_PARAM;

  const size_t padding_fill_size = rnn_data_type_size(data_type);
  if (!padding_fill_size || max_seq_length > 65535)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (layout < CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED ||
      layout > CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED)
    return CUDNN_STATUS_BAD_PARAM;
  if ((size_t)batch_size > SIZE_MAX / sizeof(*sequence_lengths))
    return CUDNN_STATUS_NOT_SUPPORTED;

  int greatest_length = 0;
  for (int index = 0; index < batch_size; ++index) {
    const int sequence_length = sequence_lengths[index];
    if (sequence_length < 0 || sequence_length > max_seq_length)
      return CUDNN_STATUS_BAD_PARAM;
    if (sequence_length > greatest_length)
      greatest_length = sequence_length;
    if (layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED && index > 0 &&
        sequence_lengths[index - 1] < sequence_length)
      return CUDNN_STATUS_BAD_PARAM;
  }
  if (layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED &&
      greatest_length != max_seq_length)
    return CUDNN_STATUS_BAD_PARAM;

  int *lengths_copy = malloc((size_t)batch_size * sizeof(*lengths_copy));
  if (!lengths_copy)
    return CUDNN_STATUS_ALLOC_FAILED;
  memcpy(lengths_copy, sequence_lengths,
         (size_t)batch_size * sizeof(*lengths_copy));

  uint8_t fill_copy[sizeof(double)] = {0};
  if (padding_fill)
    memcpy(fill_copy, padding_fill, padding_fill_size);

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDataDescriptor_t descriptor = find_rnn_data_descriptor(candidate);
  if (!descriptor) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    free(lengths_copy);
    return CUDNN_STATUS_BAD_PARAM;
  }
  free(descriptor->sequence_lengths);
  descriptor->sequence_lengths = lengths_copy;
  descriptor->data_type = data_type;
  descriptor->layout = layout;
  descriptor->max_seq_length = max_seq_length;
  descriptor->batch_size = batch_size;
  descriptor->vector_size = vector_size;
  descriptor->padding_fill_size = padding_fill_size;
  descriptor->has_padding_fill = padding_fill != NULL;
  memcpy(descriptor->padding_fill, fill_copy, sizeof(fill_copy));
  descriptor->configured = true;
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNDataDescriptor(cudnnRNNDataDescriptor_t candidate,
                          cudnnDataType_t *data_type,
                          cudnnRNNDataLayout_t *layout, int *max_seq_length,
                          int *batch_size, int *vector_size,
                          int array_length_requested, int sequence_lengths[],
                          void *padding_fill) {
  NVK_CUDNN_API_GUARD();
  if (!candidate || !data_type || !layout || !max_seq_length || !batch_size ||
      !vector_size || !padding_fill || array_length_requested < 0 ||
      (array_length_requested > 0 && !sequence_lengths))
    return CUDNN_STATUS_BAD_PARAM;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDataDescriptor_t descriptor = find_rnn_data_descriptor(candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }

  *data_type = descriptor->data_type;
  *layout = descriptor->layout;
  *max_seq_length = descriptor->max_seq_length;
  *batch_size = descriptor->batch_size;
  *vector_size = descriptor->vector_size;
  const int copy_count = array_length_requested < descriptor->batch_size
                             ? array_length_requested
                             : descriptor->batch_size;
  if (copy_count > 0)
    memcpy(sequence_lengths, descriptor->sequence_lengths,
           (size_t)copy_count * sizeof(*sequence_lengths));
  if (descriptor->has_padding_fill)
    memcpy(padding_fill, descriptor->padding_fill,
           descriptor->padding_fill_size);
  else
    memset(padding_fill, 0, descriptor->padding_fill_size);
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateRNNDescriptor(cudnnRNNDescriptor_t *descriptor_out) {
  NVK_CUDNN_API_GUARD();
  if (!descriptor_out)
    return CUDNN_STATUS_BAD_PARAM;
  *descriptor_out = NULL;

  cudnnRNNDescriptor_t descriptor = calloc(1, sizeof(*descriptor));
  if (!descriptor)
    return CUDNN_STATUS_ALLOC_FAILED;
  descriptor->clip_mode = CUDNN_RNN_CLIP_NONE;
  descriptor->clip_nan_option = CUDNN_NOT_PROPAGATE_NAN;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  descriptor->next = g_rnn_descriptors;
  g_rnn_descriptors = descriptor;
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  *descriptor_out = descriptor;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyRNNDescriptor(cudnnRNNDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_SUCCESS;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDescriptor_t descriptor = find_rnn_descriptor(candidate);
  if (!descriptor) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  cudnnRNNDescriptor_t *link = &g_rnn_descriptors;
  while (*link && *link != descriptor)
    link = &(*link)->next;
  *link = descriptor->next;
  free(descriptor);
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetRNNDescriptor_v8(cudnnRNNDescriptor_t candidate,
                         cudnnRNNAlgo_t algo, cudnnRNNMode_t cell_mode,
                         cudnnRNNBiasMode_t bias_mode,
                         cudnnDirectionMode_t direction_mode,
                         cudnnRNNInputMode_t input_mode,
                         cudnnDataType_t data_type,
                         cudnnDataType_t math_precision,
                         cudnnMathType_t math_type, int32_t input_size,
                         int32_t hidden_size, int32_t projection_size,
                         int32_t num_layers,
                         cudnnDropoutDescriptor_t dropout_desc,
                         uint32_t aux_flags) {
  NVK_CUDNN_API_GUARD();
  if (!candidate || dropout_desc == NULL ||
      !valid_rnn_enum_values(algo, cell_mode, bias_mode, direction_mode,
                             input_mode) ||
      input_size <= 0 || hidden_size <= 0 || projection_size < 0 ||
      projection_size > hidden_size || num_layers <= 0 ||
      (input_mode == CUDNN_SKIP_INPUT && input_size != hidden_size) ||
      (aux_flags != CUDNN_RNN_PADDED_IO_DISABLED &&
       aux_flags != CUDNN_RNN_PADDED_IO_ENABLED))
    return CUDNN_STATUS_BAD_PARAM;

  if (!rnn_data_type_size(data_type))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if ((data_type == CUDNN_DATA_HALF &&
       math_precision != CUDNN_DATA_HALF &&
       math_precision != CUDNN_DATA_FLOAT) ||
      (data_type == CUDNN_DATA_FLOAT && math_precision != CUDNN_DATA_FLOAT) ||
      (data_type == CUDNN_DATA_DOUBLE && math_precision != CUDNN_DATA_DOUBLE))
    return CUDNN_STATUS_NOT_SUPPORTED;

  bool math_type_supported = false;
  switch (data_type) {
  case CUDNN_DATA_HALF:
    math_type_supported =
        math_type == CUDNN_DEFAULT_MATH || math_type == CUDNN_TENSOR_OP_MATH ||
        math_type == CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
    break;
  case CUDNN_DATA_FLOAT:
    /* PyTorch 2.8 configures FMA_MATH for its non-TF32 float path. */
    math_type_supported = math_type == CUDNN_DEFAULT_MATH ||
                          math_type == CUDNN_FMA_MATH ||
                          math_type == CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
    break;
  case CUDNN_DATA_DOUBLE:
    math_type_supported = math_type == CUDNN_DEFAULT_MATH;
    break;
  default:
    break;
  }
  if (!math_type_supported)
    return CUDNN_STATUS_NOT_SUPPORTED;

  if (algo != CUDNN_RNN_ALGO_STANDARD &&
      bias_mode != CUDNN_RNN_DOUBLE_BIAS)
    return CUDNN_STATUS_NOT_SUPPORTED;
  const bool projection_enabled =
      projection_size != 0 && projection_size != hidden_size;
  if ((cell_mode != CUDNN_LSTM && projection_enabled) ||
      (projection_enabled && algo != CUDNN_RNN_ALGO_STANDARD))
    return CUDNN_STATUS_NOT_SUPPORTED;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDescriptor_t descriptor = find_rnn_descriptor(candidate);
  if (!descriptor) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  descriptor->algo = algo;
  descriptor->cell_mode = cell_mode;
  descriptor->bias_mode = bias_mode;
  descriptor->direction_mode = direction_mode;
  descriptor->input_mode = input_mode;
  descriptor->data_type = data_type;
  descriptor->math_precision = math_precision;
  descriptor->math_type = math_type;
  descriptor->input_size = input_size;
  descriptor->hidden_size = hidden_size;
  descriptor->projection_size = projection_size;
  descriptor->num_layers = num_layers;
  descriptor->dropout_desc = dropout_desc;
  descriptor->aux_flags = aux_flags;
  descriptor->configured = true;
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNDescriptor_v8(cudnnRNNDescriptor_t candidate,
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
                         uint32_t *aux_flags) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_BAD_PARAM;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDescriptor_t descriptor = find_rnn_descriptor(candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (algo)
    *algo = descriptor->algo;
  if (cell_mode)
    *cell_mode = descriptor->cell_mode;
  if (bias_mode)
    *bias_mode = descriptor->bias_mode;
  if (direction_mode)
    *direction_mode = descriptor->direction_mode;
  if (input_mode)
    *input_mode = descriptor->input_mode;
  if (data_type)
    *data_type = descriptor->data_type;
  if (math_precision)
    *math_precision = descriptor->math_precision;
  if (math_type)
    *math_type = descriptor->math_type;
  if (input_size)
    *input_size = descriptor->input_size;
  if (hidden_size)
    *hidden_size = descriptor->hidden_size;
  if (projection_size)
    *projection_size = descriptor->projection_size;
  if (num_layers)
    *num_layers = descriptor->num_layers;
  if (dropout_desc)
    *dropout_desc = descriptor->dropout_desc;
  if (aux_flags)
    *aux_flags = descriptor->aux_flags;
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t set_rnn_clip(cudnnRNNDescriptor_t candidate,
                                  cudnnRNNClipMode_t clip_mode,
                                  cudnnNanPropagation_t clip_nan_option,
                                  double left_clip, double right_clip) {
  if (!candidate || !valid_clip_mode(clip_mode) ||
      !valid_nan_option(clip_nan_option) ||
      !valid_clip_range(left_clip, right_clip))
    return CUDNN_STATUS_BAD_PARAM;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDescriptor_t descriptor = find_rnn_descriptor(candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  descriptor->clip_mode = clip_mode;
  descriptor->clip_nan_option = clip_nan_option;
  descriptor->left_clip = left_clip;
  descriptor->right_clip = right_clip;
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNSetClip_v8(cudnnRNNDescriptor_t rnn_desc,
                   cudnnRNNClipMode_t clip_mode,
                   cudnnNanPropagation_t clip_nan_option, double left_clip,
                   double right_clip) {
  NVK_CUDNN_API_GUARD();
  return set_rnn_clip(rnn_desc, clip_mode, clip_nan_option, left_clip,
                      right_clip);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNGetClip_v8(cudnnRNNDescriptor_t candidate,
                   cudnnRNNClipMode_t *clip_mode,
                   cudnnNanPropagation_t *clip_nan_option, double *left_clip,
                   double *right_clip) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_BAD_PARAM;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDescriptor_t descriptor = find_rnn_descriptor(candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (clip_mode)
    *clip_mode = descriptor->clip_mode;
  if (clip_nan_option)
    *clip_nan_option = descriptor->clip_nan_option;
  if (left_clip)
    *left_clip = descriptor->left_clip;
  if (right_clip)
    *right_clip = descriptor->right_clip;
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNSetClip_v9(cudnnRNNDescriptor_t candidate,
                   cudnnRNNClipMode_t clip_mode, double left_clip,
                   double right_clip) {
  NVK_CUDNN_API_GUARD();
  return set_rnn_clip(candidate, clip_mode, CUDNN_NOT_PROPAGATE_NAN,
                      left_clip, right_clip);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNGetClip_v9(cudnnRNNDescriptor_t candidate,
                   cudnnRNNClipMode_t *clip_mode, double *left_clip,
                   double *right_clip) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_BAD_PARAM;

  pthread_mutex_lock(&g_rnn_descriptor_lock);
  cudnnRNNDescriptor_t descriptor = find_rnn_descriptor(candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_rnn_descriptor_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (clip_mode)
    *clip_mode = descriptor->clip_mode;
  if (left_clip)
    *left_clip = descriptor->left_clip;
  if (right_clip)
    *right_clip = descriptor->right_clip;
  pthread_mutex_unlock(&g_rnn_descriptor_lock);
  return CUDNN_STATUS_SUCCESS;
}
