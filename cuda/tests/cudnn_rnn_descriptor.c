#include "cudnn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition, message)                                               \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "FAIL %s\n", message);                                  \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

static int query_rnn_data(cudnnRNNDataDescriptor_t descriptor,
                          cudnnDataType_t expected_type,
                          cudnnRNNDataLayout_t expected_layout,
                          int expected_max_seq_length, int expected_batch_size,
                          int expected_vector_size,
                          const int expected_lengths[], const void *expected_fill,
                          size_t fill_size) {
  cudnnDataType_t data_type = (cudnnDataType_t)-1;
  cudnnRNNDataLayout_t layout = (cudnnRNNDataLayout_t)-1;
  int max_seq_length = -1;
  int batch_size = -1;
  int vector_size = -1;
  int sequence_lengths[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  uint8_t padding_fill[sizeof(double)] = {0};
  if (cudnnGetRNNDataDescriptor(
          descriptor, &data_type, &layout, &max_seq_length, &batch_size,
          &vector_size, 8, sequence_lengths, padding_fill) !=
      CUDNN_STATUS_SUCCESS)
    return 0;
  return data_type == expected_type && layout == expected_layout &&
         max_seq_length == expected_max_seq_length &&
         batch_size == expected_batch_size &&
         vector_size == expected_vector_size &&
         memcmp(sequence_lengths, expected_lengths,
                (size_t)expected_batch_size * sizeof(*expected_lengths)) == 0 &&
         memcmp(padding_fill, expected_fill, fill_size) == 0;
}

static int query_rnn_descriptor(
    cudnnRNNDescriptor_t descriptor, cudnnRNNAlgo_t expected_algo,
    cudnnRNNMode_t expected_cell_mode, cudnnRNNBiasMode_t expected_bias_mode,
    cudnnDirectionMode_t expected_direction_mode,
    cudnnRNNInputMode_t expected_input_mode, cudnnDataType_t expected_data_type,
    cudnnDataType_t expected_math_precision, cudnnMathType_t expected_math_type,
    int32_t expected_input_size, int32_t expected_hidden_size,
    int32_t expected_projection_size, int32_t expected_num_layers,
    cudnnDropoutDescriptor_t expected_dropout_desc, uint32_t expected_aux_flags) {
  cudnnRNNAlgo_t algo = (cudnnRNNAlgo_t)-1;
  cudnnRNNMode_t cell_mode = (cudnnRNNMode_t)-1;
  cudnnRNNBiasMode_t bias_mode = (cudnnRNNBiasMode_t)-1;
  cudnnDirectionMode_t direction_mode = (cudnnDirectionMode_t)-1;
  cudnnRNNInputMode_t input_mode = (cudnnRNNInputMode_t)-1;
  cudnnDataType_t data_type = (cudnnDataType_t)-1;
  cudnnDataType_t math_precision = (cudnnDataType_t)-1;
  cudnnMathType_t math_type = (cudnnMathType_t)-1;
  int32_t input_size = -1;
  int32_t hidden_size = -1;
  int32_t projection_size = -1;
  int32_t num_layers = -1;
  cudnnDropoutDescriptor_t dropout_desc = NULL;
  uint32_t aux_flags = UINT32_MAX;
  if (cudnnGetRNNDescriptor_v8(
          descriptor, &algo, &cell_mode, &bias_mode, &direction_mode,
          &input_mode, &data_type, &math_precision, &math_type, &input_size,
          &hidden_size, &projection_size, &num_layers, &dropout_desc,
          &aux_flags) != CUDNN_STATUS_SUCCESS)
    return 0;
  return algo == expected_algo && cell_mode == expected_cell_mode &&
         bias_mode == expected_bias_mode &&
         direction_mode == expected_direction_mode &&
         input_mode == expected_input_mode && data_type == expected_data_type &&
         math_precision == expected_math_precision &&
         math_type == expected_math_type && input_size == expected_input_size &&
         hidden_size == expected_hidden_size &&
         projection_size == expected_projection_size &&
         num_layers == expected_num_layers &&
         dropout_desc == expected_dropout_desc && aux_flags == expected_aux_flags;
}

int main(void) {
  CHECK(CUDNN_RNN_ALGO_STANDARD == 0 &&
            CUDNN_RNN_ALGO_PERSIST_STATIC == 1 &&
            CUDNN_RNN_ALGO_PERSIST_DYNAMIC == 2 &&
            CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H == 3 &&
            CUDNN_RNN_ALGO_COUNT == 4,
        "RNN algorithm enum values match cuDNN");
  CHECK(CUDNN_RNN_RELU == 0 && CUDNN_RNN_TANH == 1 && CUDNN_LSTM == 2 &&
            CUDNN_GRU == 3 && CUDNN_RNN_NO_BIAS == 0 &&
            CUDNN_RNN_SINGLE_INP_BIAS == 1 && CUDNN_RNN_DOUBLE_BIAS == 2 &&
            CUDNN_RNN_SINGLE_REC_BIAS == 3,
        "RNN cell and bias enum values match cuDNN");
  CHECK(CUDNN_UNIDIRECTIONAL == 0 && CUDNN_BIDIRECTIONAL == 1 &&
            CUDNN_LINEAR_INPUT == 0 && CUDNN_SKIP_INPUT == 1 &&
            CUDNN_RNN_CLIP_NONE == 0 && CUDNN_RNN_CLIP_MINMAX == 1,
        "RNN mode and clip enum values match cuDNN");
  CHECK(CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED == 0 &&
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED == 1 &&
            CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED == 2 &&
            CUDNN_RNN_PADDED_IO_DISABLED == 0 &&
            CUDNN_RNN_PADDED_IO_ENABLED == 1,
        "RNN data layout and padded-I/O values match cuDNN");

  cudnnRNNDataDescriptor_t data_desc = NULL;
  CHECK(cudnnCreateRNNDataDescriptor(NULL) == CUDNN_STATUS_BAD_PARAM,
        "data descriptor create rejects null output");
  CHECK(cudnnCreateRNNDataDescriptor(&data_desc) == CUDNN_STATUS_SUCCESS &&
            data_desc != NULL,
        "create RNN data descriptor");

  cudnnDataType_t data_type_out = CUDNN_DATA_DOUBLE;
  cudnnRNNDataLayout_t layout_out = CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED;
  int max_seq_length_out = 81;
  int batch_size_out = 82;
  int vector_size_out = 83;
  int sequence_lengths_out[4] = {91, 92, 93, 94};
  float padding_fill_out = -7.0f;
  CHECK(cudnnGetRNNDataDescriptor(
            data_desc, &data_type_out, &layout_out, &max_seq_length_out,
            &batch_size_out, &vector_size_out, 4, sequence_lengths_out,
            &padding_fill_out) == CUDNN_STATUS_BAD_PARAM &&
            data_type_out == CUDNN_DATA_DOUBLE &&
            layout_out == CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED &&
            max_seq_length_out == 81 && batch_size_out == 82 &&
            vector_size_out == 83 && sequence_lengths_out[0] == 91 &&
            padding_fill_out == -7.0f,
        "get rejects unconfigured descriptor without changing outputs");

  const int unpacked_lengths[] = {5, 2, 0, 3};
  float padding_fill = 1.25f;
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 5, 4, 3,
            unpacked_lengths, &padding_fill) == CUDNN_STATUS_SUCCESS,
        "set sequence-major padded metadata");
  const int preserved_unpacked_lengths[] = {5, 2, 0, 3};
  padding_fill = 9.5f;
  CHECK(query_rnn_data(data_desc, CUDNN_DATA_FLOAT,
                       CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 5, 4, 3,
                       preserved_unpacked_lengths, &(float){1.25f},
                       sizeof(float)),
        "get returns copied lengths and typed padding fill");

  int prefix_lengths[3] = {-1, -1, -1};
  CHECK(cudnnGetRNNDataDescriptor(
            data_desc, &data_type_out, &layout_out, &max_seq_length_out,
            &batch_size_out, &vector_size_out, 2, prefix_lengths,
            &padding_fill_out) == CUDNN_STATUS_SUCCESS &&
            prefix_lengths[0] == 5 && prefix_lengths[1] == 2 &&
            prefix_lengths[2] == -1,
        "get copies only the requested sequence-length prefix");
  CHECK(cudnnGetRNNDataDescriptor(
            data_desc, &data_type_out, &layout_out, &max_seq_length_out,
            &batch_size_out, &vector_size_out, 0, NULL, &padding_fill_out) ==
            CUDNN_STATUS_SUCCESS,
        "get permits a null sequence array when zero elements are requested");
  int oversized_lengths[6] = {-1, -1, -1, -1, -1, -1};
  CHECK(cudnnGetRNNDataDescriptor(
            data_desc, &data_type_out, &layout_out, &max_seq_length_out,
            &batch_size_out, &vector_size_out, 6, oversized_lengths,
            &padding_fill_out) == CUDNN_STATUS_SUCCESS &&
            memcmp(oversized_lengths, preserved_unpacked_lengths,
                   sizeof(preserved_unpacked_lengths)) == 0 &&
            oversized_lengths[4] == -1 && oversized_lengths[5] == -1,
        "get does not read beyond the stored sequence-length array");

  int invalid_lengths[] = {5, 2, 6, 3};
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 5, 4, 3, invalid_lengths,
            NULL) == CUDNN_STATUS_BAD_PARAM &&
            query_rnn_data(data_desc, CUDNN_DATA_FLOAT,
                           CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 5, 4, 3,
                           preserved_unpacked_lengths, &(float){1.25f},
                           sizeof(float)),
        "bad sequence lengths fail atomically");
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 5, 4, 3,
            preserved_unpacked_lengths, NULL) == CUDNN_STATUS_SUCCESS,
        "null padding fill is accepted");
  float undefined_fill = -7.0f;
  CHECK(cudnnGetRNNDataDescriptor(
            data_desc, &data_type_out, &layout_out, &max_seq_length_out,
            &batch_size_out, &vector_size_out, 4, sequence_lengths_out,
            &undefined_fill) == CUDNN_STATUS_SUCCESS &&
            undefined_fill == 0.0f,
        "null input padding fill is represented by a deterministic zero value");

  const int packed_lengths[] = {5, 4, 2, 0};
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED, 5, 4, 3, packed_lengths,
            NULL) == CUDNN_STATUS_SUCCESS,
        "set packed layout with descending lengths and matching maximum");
  int unsorted_packed_lengths[] = {5, 2, 4, 0};
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED, 5, 4, 3,
            unsorted_packed_lengths, NULL) == CUDNN_STATUS_BAD_PARAM &&
            query_rnn_data(data_desc, CUDNN_DATA_FLOAT,
                           CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED, 5, 4, 3,
                           packed_lengths, &(float){0.0f}, sizeof(float)),
        "packed layout rejects unsorted lengths without changing state");
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED, 6, 4, 3, packed_lengths,
            NULL) == CUDNN_STATUS_BAD_PARAM,
        "packed layout requires maxSeqLength to match the greatest length");
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED, 5, 4, 3,
            unpacked_lengths, NULL) == CUDNN_STATUS_SUCCESS,
        "batch-major padded layout accepts unsorted lengths");

  const uint16_t half_padding_fill = UINT16_C(0x3c00);
  const int one_length[] = {1};
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_HALF,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 1, 1, 2, one_length,
            (void *)&half_padding_fill) == CUDNN_STATUS_SUCCESS,
        "FP16 RNN data padding metadata is supported");
  CHECK(query_rnn_data(data_desc, CUDNN_DATA_HALF,
                       CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 1, 1, 2,
                       one_length, &half_padding_fill, sizeof(half_padding_fill)),
        "FP16 RNN data descriptor round trips typed padding fill");
  const double double_padding_fill = -0.75;
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_DOUBLE,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 1, 1, 2, one_length,
            (void *)&double_padding_fill) == CUDNN_STATUS_SUCCESS &&
            query_rnn_data(data_desc, CUDNN_DATA_DOUBLE,
                           CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 1, 1, 2,
                           one_length, &double_padding_fill,
                           sizeof(double_padding_fill)),
        "FP64 RNN data descriptor round trips typed padding fill");
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_BFLOAT16,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 1, 1, 2, one_length,
            NULL) == CUDNN_STATUS_NOT_SUPPORTED,
        "RNN data rejects unsupported element types");
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            (cudnnRNNDataLayout_t)99, 1, 1, 2, one_length, NULL) ==
            CUDNN_STATUS_BAD_PARAM,
        "RNN data rejects invalid layouts");
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 65536, 1, 2,
            (const int[]){1}, NULL) == CUDNN_STATUS_NOT_SUPPORTED,
        "RNN data rejects maximum lengths above the cuDNN limit");
  CHECK(cudnnSetRNNDataDescriptor(
            data_desc, CUDNN_DATA_FLOAT,
            CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, 1, 0, 2, one_length,
            NULL) == CUDNN_STATUS_BAD_PARAM,
        "RNN data rejects non-positive batch dimensions");
  CHECK(cudnnGetRNNDataDescriptor(
            data_desc, NULL, &layout_out, &max_seq_length_out, &batch_size_out,
            &vector_size_out, 0, NULL, &padding_fill_out) ==
            CUDNN_STATUS_BAD_PARAM,
        "RNN data get requires mandatory output pointers");
  CHECK(cudnnGetRNNDataDescriptor(
            data_desc, &data_type_out, &layout_out, &max_seq_length_out,
            &batch_size_out, &vector_size_out, -1, NULL, &padding_fill_out) ==
            CUDNN_STATUS_BAD_PARAM,
        "RNN data get rejects negative requested array size");
  CHECK(cudnnGetRNNDataDescriptor(
            data_desc, &data_type_out, &layout_out, &max_seq_length_out,
            &batch_size_out, &vector_size_out, 1, NULL, &padding_fill_out) ==
            CUDNN_STATUS_BAD_PARAM,
        "RNN data get requires sequence output when a positive size is requested");
  CHECK(cudnnDestroyRNNDataDescriptor(NULL) == CUDNN_STATUS_SUCCESS,
        "RNN data destroy accepts null");
  CHECK(cudnnDestroyRNNDataDescriptor(data_desc) == CUDNN_STATUS_SUCCESS &&
            cudnnDestroyRNNDataDescriptor(data_desc) == CUDNN_STATUS_BAD_PARAM,
        "RNN data destroy removes only registered descriptors");

  cudnnRNNDescriptor_t rnn_desc = NULL;
  CHECK(cudnnCreateRNNDescriptor(NULL) == CUDNN_STATUS_BAD_PARAM,
        "RNN descriptor create rejects null output");
  CHECK(cudnnCreateRNNDescriptor(&rnn_desc) == CUDNN_STATUS_SUCCESS &&
            rnn_desc != NULL,
        "create RNN descriptor");
  cudnnRNNClipMode_t clip_mode_out = CUDNN_RNN_CLIP_MINMAX;
  cudnnNanPropagation_t nan_option_out = CUDNN_PROPAGATE_NAN;
  double left_clip_out = -99.0;
  double right_clip_out = 99.0;
  CHECK(cudnnRNNGetClip_v8(rnn_desc, &clip_mode_out, &nan_option_out,
                           &left_clip_out, &right_clip_out) ==
            CUDNN_STATUS_BAD_PARAM &&
            clip_mode_out == CUDNN_RNN_CLIP_MINMAX &&
            nan_option_out == CUDNN_PROPAGATE_NAN && left_clip_out == -99.0 &&
            right_clip_out == 99.0,
        "clip getter rejects unconfigured descriptor without changing outputs");
  CHECK(cudnnRNNSetClip_v9(rnn_desc, CUDNN_RNN_CLIP_MINMAX, -1.0, 1.0) ==
            CUDNN_STATUS_BAD_PARAM,
        "clip setter requires configured RNN descriptor");

  int opaque_dropout_storage = 0;
  cudnnDropoutDescriptor_t dropout_desc =
      (cudnnDropoutDescriptor_t)&opaque_dropout_storage;
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_BIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH, 7, 9, 9, 2,
            dropout_desc, CUDNN_RNN_PADDED_IO_ENABLED) == CUDNN_STATUS_SUCCESS,
        "set PyTorch 2.8 compatible FP32 RNN metadata");
  CHECK(query_rnn_descriptor(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_BIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH, 7, 9, 9, 2,
            dropout_desc, CUDNN_RNN_PADDED_IO_ENABLED),
        "get RNN v8 fields round trip including dropout pointer and aux flags");
  CHECK(cudnnGetRNNDescriptor_v8(
            rnn_desc, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
            NULL, NULL, NULL, NULL, NULL) == CUDNN_STATUS_SUCCESS,
        "RNN v8 getter permits omitted optional outputs");
  CHECK(cudnnRNNGetClip_v9(rnn_desc, &clip_mode_out, &left_clip_out,
                           &right_clip_out) == CUDNN_STATUS_SUCCESS &&
            clip_mode_out == CUDNN_RNN_CLIP_NONE && left_clip_out == 0.0 &&
            right_clip_out == 0.0,
        "new RNN descriptor starts with clipping disabled");

  CHECK(cudnnRNNSetClip_v8(rnn_desc, CUDNN_RNN_CLIP_MINMAX,
                           CUDNN_PROPAGATE_NAN, -1.5, 2.25) ==
            CUDNN_STATUS_SUCCESS &&
            cudnnRNNGetClip_v8(rnn_desc, &clip_mode_out, &nan_option_out,
                               &left_clip_out, &right_clip_out) ==
                CUDNN_STATUS_SUCCESS &&
            clip_mode_out == CUDNN_RNN_CLIP_MINMAX &&
            nan_option_out == CUDNN_PROPAGATE_NAN && left_clip_out == -1.5 &&
            right_clip_out == 2.25,
        "v8 clip mode, NaN option, and range round trip");
  CHECK(cudnnRNNSetClip_v9(rnn_desc, CUDNN_RNN_CLIP_MINMAX, -3.0, 4.0) ==
            CUDNN_STATUS_SUCCESS &&
            cudnnRNNGetClip_v9(rnn_desc, &clip_mode_out, &left_clip_out,
                               &right_clip_out) == CUDNN_STATUS_SUCCESS &&
            clip_mode_out == CUDNN_RNN_CLIP_MINMAX && left_clip_out == -3.0 &&
            right_clip_out == 4.0,
        "v9 clip mode and range round trip");
  CHECK(cudnnRNNGetClip_v9(rnn_desc, NULL, NULL, NULL) == CUDNN_STATUS_SUCCESS,
        "clip v9 getter permits omitted optional outputs");
  CHECK(cudnnRNNSetClip_v9(rnn_desc, CUDNN_RNN_CLIP_MINMAX, 2.0, -2.0) ==
            CUDNN_STATUS_BAD_PARAM &&
            cudnnRNNSetClip_v9(rnn_desc, CUDNN_RNN_CLIP_MINMAX, NAN, 2.0) ==
                CUDNN_STATUS_BAD_PARAM &&
            cudnnRNNSetClip_v9(rnn_desc, (cudnnRNNClipMode_t)7, -1.0, 1.0) ==
                CUDNN_STATUS_BAD_PARAM &&
            cudnnRNNSetClip_v8(rnn_desc, CUDNN_RNN_CLIP_MINMAX,
                               (cudnnNanPropagation_t)7, -1.0, 1.0) ==
                CUDNN_STATUS_BAD_PARAM &&
            cudnnRNNGetClip_v9(rnn_desc, &clip_mode_out, &left_clip_out,
                               &right_clip_out) == CUDNN_STATUS_SUCCESS &&
            clip_mode_out == CUDNN_RNN_CLIP_MINMAX && left_clip_out == -3.0 &&
            right_clip_out == 4.0,
        "invalid clip updates fail atomically");

  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, (cudnnRNNAlgo_t)4, CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS,
            CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT,
            CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 7, 9, 9, 2, dropout_desc,
            CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_BAD_PARAM,
        "RNN v8 set rejects an invalid algorithm enum");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, (cudnnRNNMode_t)4,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 7, 9, 9, 2,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_BAD_PARAM,
        "RNN v8 set rejects an invalid cell enum");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 7, 9, 9, 0,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_BAD_PARAM,
        "RNN v8 set rejects zero layers");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_DOUBLE, CUDNN_DEFAULT_MATH, 7, 9, 9, 2,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) ==
            CUDNN_STATUS_NOT_SUPPORTED,
        "RNN v8 set rejects incompatible compute precision");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 7, 9, 9, 2,
            NULL, CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_BAD_PARAM,
        "RNN v8 set requires a dropout descriptor handle");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 7, 9, 9, 2,
            dropout_desc, 2) == CUDNN_STATUS_BAD_PARAM,
        "RNN v8 set rejects unknown auxiliary flags");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_LSTM,
            CUDNN_RNN_SINGLE_INP_BIAS, CUDNN_UNIDIRECTIONAL,
            CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
            CUDNN_DEFAULT_MATH, 7, 9, 9, 2, dropout_desc,
            CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_NOT_SUPPORTED,
        "non-standard algorithms reject non-double bias");
  CHECK(query_rnn_descriptor(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_BIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH, 7, 9, 9, 2,
            dropout_desc, CUDNN_RNN_PADDED_IO_ENABLED),
        "failed RNN v8 updates preserve configured metadata");

  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_GRU,
            CUDNN_RNN_SINGLE_REC_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_HALF, CUDNN_DATA_FLOAT, CUDNN_TENSOR_OP_MATH, 9, 9, 9, 1,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_SUCCESS &&
            query_rnn_descriptor(
                rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_GRU,
                CUDNN_RNN_SINGLE_REC_BIAS, CUDNN_UNIDIRECTIONAL,
                CUDNN_LINEAR_INPUT, CUDNN_DATA_HALF, CUDNN_DATA_FLOAT,
                CUDNN_TENSOR_OP_MATH, 9, 9, 9, 1, dropout_desc,
                CUDNN_RNN_PADDED_IO_DISABLED),
        "FP16 RNN metadata accepts FP32 math precision and tensor math");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_RNN_RELU,
            CUDNN_RNN_NO_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_SKIP_INPUT,
            CUDNN_DATA_DOUBLE, CUDNN_DATA_DOUBLE, CUDNN_DEFAULT_MATH, 9, 9, 9,
            1, dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_SUCCESS &&
            query_rnn_descriptor(
                rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_RNN_RELU,
                CUDNN_RNN_NO_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_SKIP_INPUT,
                CUDNN_DATA_DOUBLE, CUDNN_DATA_DOUBLE, CUDNN_DEFAULT_MATH, 9, 9,
                9, 1, dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED),
        "FP64 RNN metadata accepts double compute and skip-input dimensions");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_GRU,
            CUDNN_RNN_SINGLE_INP_BIAS, CUDNN_BIDIRECTIONAL,
            CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
            CUDNN_DEFAULT_MATH, 4, 9, 9, 1, dropout_desc,
            CUDNN_RNN_PADDED_IO_ENABLED) == CUDNN_STATUS_SUCCESS &&
            query_rnn_descriptor(
                rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_GRU,
                CUDNN_RNN_SINGLE_INP_BIAS, CUDNN_BIDIRECTIONAL,
                CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT,
                CUDNN_DEFAULT_MATH, 4, 9, 9, 1, dropout_desc,
                CUDNN_RNN_PADDED_IO_ENABLED),
        "standard algorithm accepts single-input-bias metadata");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, CUDNN_RNN_TANH,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 4, 9, 9, 1,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_SUCCESS &&
            query_rnn_descriptor(
                rnn_desc, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, CUDNN_RNN_TANH,
                CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
                CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 4, 9, 9,
                1, dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED),
        "dynamic-persistent RNN metadata accepts double bias");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_RNN_TANH,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 4, 9, 9, 1,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_SUCCESS &&
            query_rnn_descriptor(
                rnn_desc, CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_RNN_TANH,
                CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
                CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 4, 9, 9,
                1, dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED),
        "static-persistent RNN metadata accepts double bias");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H, CUDNN_GRU,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 4, 9, 9, 1,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) == CUDNN_STATUS_SUCCESS &&
            query_rnn_descriptor(
                rnn_desc, CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H, CUDNN_GRU,
                CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
                CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 4, 9, 9,
                1, dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED),
        "small-hidden-state persistent RNN metadata accepts double bias");
  CHECK(cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H, CUDNN_LSTM,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 4, 9, 5, 1,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED) ==
            CUDNN_STATUS_NOT_SUPPORTED,
        "non-standard RNN algorithms reject LSTM projection metadata");
  CHECK(query_rnn_descriptor(
            rnn_desc, CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H, CUDNN_GRU,
            CUDNN_RNN_DOUBLE_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_DEFAULT_MATH, 4, 9, 9, 1,
            dropout_desc, CUDNN_RNN_PADDED_IO_DISABLED),
        "unsupported projection leaves descriptor fields unchanged");

  CHECK(cudnnDestroyRNNDescriptor(NULL) == CUDNN_STATUS_SUCCESS,
        "RNN descriptor destroy accepts null");
  CHECK(cudnnDestroyRNNDescriptor(rnn_desc) == CUDNN_STATUS_SUCCESS &&
            cudnnDestroyRNNDescriptor(rnn_desc) == CUDNN_STATUS_BAD_PARAM,
        "RNN descriptor destroy removes only registered descriptors");

  puts("PASS cuDNN RNN descriptor metadata and clip ABI");
  return 0;
}
