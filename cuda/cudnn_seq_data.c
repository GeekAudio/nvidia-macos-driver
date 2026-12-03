#include "include/cudnn.h"
#include "cudnn_api_lock.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

struct cudnnSeqDataStruct {
  bool configured;
  cudnnDataType_t data_type;
  int dimensions[CUDNN_SEQDATA_DIM_COUNT];
  cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT];
  size_t sequence_length_count;
  int *sequence_lengths;
  struct cudnnSeqDataStruct *next;
};

static pthread_mutex_t g_sequence_data_lock = PTHREAD_MUTEX_INITIALIZER;
static cudnnSeqDataDescriptor_t g_sequence_data_descriptors;

static cudnnSeqDataDescriptor_t
find_sequence_data_descriptor(cudnnSeqDataDescriptor_t candidate) {
  for (cudnnSeqDataDescriptor_t descriptor = g_sequence_data_descriptors;
       descriptor; descriptor = descriptor->next) {
    if (descriptor == candidate)
      return descriptor;
  }
  return NULL;
}

static bool is_known_data_type(cudnnDataType_t data_type) {
  return data_type >= CUDNN_DATA_FLOAT && data_type <= CUDNN_DATA_FP8_E5M3;
}

static bool is_supported_sequence_data_type(cudnnDataType_t data_type) {
  return data_type == CUDNN_DATA_FLOAT || data_type == CUDNN_DATA_DOUBLE ||
         data_type == CUDNN_DATA_HALF;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateSeqDataDescriptor(cudnnSeqDataDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
  if (!out)
    return CUDNN_STATUS_BAD_PARAM;
  *out = NULL;

  cudnnSeqDataDescriptor_t descriptor = calloc(1, sizeof(*descriptor));
  if (!descriptor)
    return CUDNN_STATUS_ALLOC_FAILED;

  pthread_mutex_lock(&g_sequence_data_lock);
  descriptor->next = g_sequence_data_descriptors;
  g_sequence_data_descriptors = descriptor;
  pthread_mutex_unlock(&g_sequence_data_lock);
  *out = descriptor;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroySeqDataDescriptor(cudnnSeqDataDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_SUCCESS;

  pthread_mutex_lock(&g_sequence_data_lock);
  cudnnSeqDataDescriptor_t descriptor =
      find_sequence_data_descriptor(candidate);
  if (!descriptor) {
    pthread_mutex_unlock(&g_sequence_data_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  cudnnSeqDataDescriptor_t *link = &g_sequence_data_descriptors;
  while (*link && *link != descriptor)
    link = &(*link)->next;
  *link = descriptor->next;
  free(descriptor->sequence_lengths);
  free(descriptor);
  pthread_mutex_unlock(&g_sequence_data_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetSeqDataDescriptor(cudnnSeqDataDescriptor_t candidate,
                          cudnnDataType_t data_type, int nb_dims,
                          const int dim_a[], const cudnnSeqDataAxis_t axes[],
                          size_t sequence_length_count,
                          const int sequence_lengths[], void *padding_fill) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_BAD_PARAM;
  if (nb_dims <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (nb_dims != CUDNN_SEQDATA_DIM_COUNT)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (!dim_a || !axes)
    return CUDNN_STATUS_BAD_PARAM;
  if (!is_known_data_type(data_type))
    return CUDNN_STATUS_BAD_PARAM;
  if (!is_supported_sequence_data_type(data_type) || padding_fill)
    return CUDNN_STATUS_NOT_SUPPORTED;

  unsigned seen_axes = 0;
  for (int index = 0; index < CUDNN_SEQDATA_DIM_COUNT; ++index) {
    const int axis = (int)axes[index];
    if (axis < CUDNN_SEQDATA_TIME_DIM || axis > CUDNN_SEQDATA_VECT_DIM ||
        (seen_axes & (1u << (unsigned)axis)))
      return CUDNN_STATUS_BAD_PARAM;
    seen_axes |= 1u << (unsigned)axis;
    if (dim_a[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
  }
  if (seen_axes != (1u << CUDNN_SEQDATA_DIM_COUNT) - 1u ||
      axes[CUDNN_SEQDATA_DIM_COUNT - 1] != CUDNN_SEQDATA_VECT_DIM)
    return CUDNN_STATUS_BAD_PARAM;

  const size_t batch_count = (size_t)dim_a[CUDNN_SEQDATA_BATCH_DIM];
  const size_t beam_count = (size_t)dim_a[CUDNN_SEQDATA_BEAM_DIM];
  if (beam_count == 0 || batch_count > SIZE_MAX / beam_count)
    return CUDNN_STATUS_NOT_SUPPORTED;
  const size_t expected_sequence_count = batch_count * beam_count;
  if (sequence_length_count != expected_sequence_count || !sequence_lengths)
    return CUDNN_STATUS_BAD_PARAM;
  if (expected_sequence_count > SIZE_MAX / sizeof(*sequence_lengths))
    return CUDNN_STATUS_NOT_SUPPORTED;

  const int max_sequence_length = dim_a[CUDNN_SEQDATA_TIME_DIM];
  for (size_t index = 0; index < expected_sequence_count; ++index) {
    if (sequence_lengths[index] < 0 ||
        sequence_lengths[index] > max_sequence_length)
      return CUDNN_STATUS_BAD_PARAM;
  }

  int *lengths_copy = malloc(expected_sequence_count * sizeof(*lengths_copy));
  if (!lengths_copy)
    return CUDNN_STATUS_ALLOC_FAILED;
  for (size_t index = 0; index < expected_sequence_count; ++index)
    lengths_copy[index] = sequence_lengths[index];

  pthread_mutex_lock(&g_sequence_data_lock);
  cudnnSeqDataDescriptor_t descriptor =
      find_sequence_data_descriptor(candidate);
  if (!descriptor) {
    pthread_mutex_unlock(&g_sequence_data_lock);
    free(lengths_copy);
    return CUDNN_STATUS_BAD_PARAM;
  }
  for (int axis = 0; axis < CUDNN_SEQDATA_DIM_COUNT; ++axis)
    descriptor->dimensions[axis] = dim_a[axis];
  for (int index = 0; index < CUDNN_SEQDATA_DIM_COUNT; ++index)
    descriptor->axes[index] = axes[index];
  descriptor->data_type = data_type;
  descriptor->sequence_length_count = expected_sequence_count;
  free(descriptor->sequence_lengths);
  descriptor->sequence_lengths = lengths_copy;
  descriptor->configured = true;
  pthread_mutex_unlock(&g_sequence_data_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetSeqDataDescriptor(const cudnnSeqDataDescriptor_t candidate,
                          cudnnDataType_t *data_type, int *nb_dims,
                          int nb_dims_requested, int dim_a[],
                          cudnnSeqDataAxis_t axes[],
                          size_t *sequence_length_count,
                          size_t sequence_length_size_requested,
                          int sequence_lengths[], void *padding_fill) {
  NVK_CUDNN_API_GUARD();
  (void)padding_fill; /* Set accepts only NULL, so no fill value is stored. */
  if (!candidate || nb_dims_requested < 0)
    return CUDNN_STATUS_BAD_PARAM;

  pthread_mutex_lock(&g_sequence_data_lock);
  cudnnSeqDataDescriptor_t descriptor =
      find_sequence_data_descriptor((cudnnSeqDataDescriptor_t)candidate);
  if (!descriptor || !descriptor->configured) {
    pthread_mutex_unlock(&g_sequence_data_lock);
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (data_type)
    *data_type = descriptor->data_type;
  if (nb_dims)
    *nb_dims = CUDNN_SEQDATA_DIM_COUNT;

  const int dimension_copy_count =
      nb_dims_requested < CUDNN_SEQDATA_DIM_COUNT
          ? nb_dims_requested
          : CUDNN_SEQDATA_DIM_COUNT;
  if (dim_a) {
    for (int index = 0; index < dimension_copy_count; ++index)
      dim_a[index] = descriptor->dimensions[index];
  }
  if (axes) {
    for (int index = 0; index < dimension_copy_count; ++index)
      axes[index] = descriptor->axes[index];
  }
  if (sequence_length_count)
    *sequence_length_count = descriptor->sequence_length_count;
  if (sequence_lengths) {
    const size_t sequence_copy_count =
        sequence_length_size_requested < descriptor->sequence_length_count
            ? sequence_length_size_requested
            : descriptor->sequence_length_count;
    for (size_t index = 0; index < sequence_copy_count; ++index)
      sequence_lengths[index] = descriptor->sequence_lengths[index];
  }
  pthread_mutex_unlock(&g_sequence_data_lock);
  return CUDNN_STATUS_SUCCESS;
}
