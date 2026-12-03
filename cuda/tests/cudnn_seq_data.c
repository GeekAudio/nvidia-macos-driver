#include "cudnn.h"

#include <stdio.h>
#include <string.h>

#define CHECK(condition, message)                                               \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "FAIL %s\n", message);                                  \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

static int descriptor_matches(cudnnSeqDataDescriptor_t descriptor,
                              const int dimensions[4],
                              const cudnnSeqDataAxis_t axes[4],
                              const int lengths[6]) {
  cudnnDataType_t data_type = CUDNN_DATA_DOUBLE;
  int dimensions_out[4] = {0};
  cudnnSeqDataAxis_t axes_out[4] = {
      CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_TIME_DIM,
      CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_TIME_DIM};
  size_t length_count = 0;
  int lengths_out[6] = {0};
  int nb_dims = 0;
  if (cudnnGetSeqDataDescriptor(
          descriptor, &data_type, &nb_dims, 4, dimensions_out, axes_out,
          &length_count, 6, lengths_out, NULL) != CUDNN_STATUS_SUCCESS)
    return 0;
  return data_type == CUDNN_DATA_FLOAT && nb_dims == 4 && length_count == 6 &&
         memcmp(dimensions_out, dimensions, sizeof(dimensions_out)) == 0 &&
         memcmp(axes_out, axes, sizeof(axes_out)) == 0 &&
         memcmp(lengths_out, lengths, sizeof(lengths_out)) == 0;
}

int main(void) {
  const int dimensions[CUDNN_SEQDATA_DIM_COUNT] = {5, 2, 3, 4};
  const cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT] = {
      CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_BEAM_DIM,
      CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_VECT_DIM};
  const int lengths[] = {5, 0, 3, 4, 1, 2};
  cudnnSeqDataDescriptor_t descriptor = NULL;
  CHECK(cudnnCreateSeqDataDescriptor(NULL) == CUDNN_STATUS_BAD_PARAM,
        "create rejects null output");
  CHECK(cudnnCreateSeqDataDescriptor(&descriptor) == CUDNN_STATUS_SUCCESS &&
            descriptor != NULL,
        "create sequence data descriptor");
  CHECK(cudnnGetSeqDataDescriptor(descriptor, NULL, NULL, 0, NULL, NULL, NULL,
                                  0, NULL, NULL) == CUDNN_STATUS_BAD_PARAM,
        "get rejects unconfigured descriptor");

  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, dimensions,
                                  axes, 6, lengths, NULL) ==
            CUDNN_STATUS_SUCCESS,
        "set valid sequence metadata");
  CHECK(descriptor_matches(descriptor, dimensions, axes, lengths),
        "roundtrip sequence metadata");
  cudnnDataType_t stored_data_type = CUDNN_DATA_FLOAT;
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_HALF, 4, dimensions,
                                  axes, 6, lengths, NULL) ==
            CUDNN_STATUS_SUCCESS &&
            cudnnGetSeqDataDescriptor(descriptor, &stored_data_type, NULL, 0,
                                      NULL, NULL, NULL, 0, NULL, NULL) ==
                CUDNN_STATUS_SUCCESS &&
            stored_data_type == CUDNN_DATA_HALF,
        "set and get half data type");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_DOUBLE, 4, dimensions,
                                  axes, 6, lengths, NULL) ==
            CUDNN_STATUS_SUCCESS &&
            cudnnGetSeqDataDescriptor(descriptor, &stored_data_type, NULL, 0,
                                      NULL, NULL, NULL, 0, NULL, NULL) ==
                CUDNN_STATUS_SUCCESS &&
            stored_data_type == CUDNN_DATA_DOUBLE,
        "set and get double data type");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, dimensions,
                                  axes, 6, lengths, NULL) ==
            CUDNN_STATUS_SUCCESS,
        "restore float metadata for validation cases");

  int short_dimensions[2] = {-1, -1};
  cudnnSeqDataAxis_t short_axes[2] = {(cudnnSeqDataAxis_t)-1,
                                     (cudnnSeqDataAxis_t)-1};
  int short_lengths[4] = {-1, -1, -1, -1};
  size_t required_lengths = 0;
  int required_dimensions = 0;
  CHECK(cudnnGetSeqDataDescriptor(
            descriptor, NULL, &required_dimensions, 2, short_dimensions,
            short_axes, &required_lengths, 4, short_lengths, NULL) ==
            CUDNN_STATUS_SUCCESS &&
            required_dimensions == 4 && required_lengths == 6 &&
            short_dimensions[0] == dimensions[0] &&
            short_dimensions[1] == dimensions[1] &&
            short_axes[0] == axes[0] && short_axes[1] == axes[1] &&
            memcmp(short_lengths, lengths, sizeof(short_lengths)) == 0,
        "get reports required sizes and copies requested prefixes");
  CHECK(cudnnGetSeqDataDescriptor(descriptor, NULL, NULL, 4, NULL, NULL, NULL,
                                  6, NULL, NULL) == CUDNN_STATUS_SUCCESS,
        "get ignores capacities for null arrays");

  int invalid_dims[4] = {5, 2, 3, 4};
  cudnnSeqDataAxis_t invalid_axes[4] = {
      CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_BATCH_DIM,
      CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_VECT_DIM};
  int invalid_lengths[6] = {6, 0, 3, 4, 1, 2};
  int guard = 0;
  cudnnSeqDataDescriptor_t invalid_descriptor =
      (cudnnSeqDataDescriptor_t)&guard;
  CHECK(cudnnSetSeqDataDescriptor(invalid_descriptor, CUDNN_DATA_FLOAT, 4,
                                  dimensions, axes, 6, lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set rejects unregistered descriptor");
  CHECK(cudnnGetSeqDataDescriptor(invalid_descriptor, NULL, NULL, 0, NULL,
                                  NULL, NULL, 0, NULL, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "get rejects unregistered descriptor");
  CHECK(cudnnDestroySeqDataDescriptor(invalid_descriptor) ==
            CUDNN_STATUS_BAD_PARAM,
        "destroy rejects unregistered descriptor");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 0, dimensions,
                                  axes, 6, lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set rejects zero rank");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 3, dimensions,
                                  axes, 6, lengths, NULL) ==
            CUDNN_STATUS_NOT_SUPPORTED,
        "set rejects unsupported rank");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, dimensions,
                                  axes, 5, lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set requires one length per batch and beam");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, dimensions,
                                  invalid_axes, 6, lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set rejects duplicate axes");
  const cudnnSeqDataAxis_t non_inner_vector_axes[4] = {
      CUDNN_SEQDATA_TIME_DIM, CUDNN_SEQDATA_VECT_DIM,
      CUDNN_SEQDATA_BATCH_DIM, CUDNN_SEQDATA_BEAM_DIM};
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, dimensions,
                                  non_inner_vector_axes, 6, lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set requires vector to be the innermost axis");
  invalid_dims[CUDNN_SEQDATA_BEAM_DIM] = 0;
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, invalid_dims,
                                  axes, 6, lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set rejects non-positive dimensions");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, dimensions,
                                  axes, 6, invalid_lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set rejects sequence length greater than time dimension");
  invalid_lengths[0] = -1;
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, dimensions,
                                  axes, 6, invalid_lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set rejects negative sequence length");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_FLOAT, 4, dimensions,
                                  axes, 6, lengths, &guard) ==
            CUDNN_STATUS_NOT_SUPPORTED,
        "set rejects unsupported padding fill");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, CUDNN_DATA_BFLOAT16, 4,
                                  dimensions, axes, 6, lengths, NULL) ==
            CUDNN_STATUS_NOT_SUPPORTED,
        "set rejects unsupported data type");
  CHECK(cudnnSetSeqDataDescriptor(descriptor, (cudnnDataType_t)99, 4,
                                  dimensions, axes, 6, lengths, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "set rejects invalid data type");
  CHECK(descriptor_matches(descriptor, dimensions, axes, lengths),
        "invalid set calls preserve configured metadata");

  CHECK(cudnnDestroySeqDataDescriptor(NULL) == CUDNN_STATUS_SUCCESS,
        "destroy accepts null");
  CHECK(cudnnDestroySeqDataDescriptor(descriptor) == CUDNN_STATUS_SUCCESS,
        "destroy sequence data descriptor");
  puts("PASS cuDNN sequence data descriptor host metadata ABI");
  return 0;
}
