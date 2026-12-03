#ifndef NVK_CUDNN_RNN_LSTM_F32_TEST_DATA_H
#define NVK_CUDNN_RNN_LSTM_F32_TEST_DATA_H

#include <stdint.h>

enum {
  NVK_RNN_FIXTURE_TIME = 3,
  NVK_RNN_FIXTURE_BATCH = 2,
  NVK_RNN_FIXTURE_INPUT = 2,
  NVK_RNN_FIXTURE_HIDDEN = 2,
  NVK_RNN_FIXTURE_WEIGHT_ELEMENTS = 48
};

static const int32_t nvk_rnn_fixture_lengths[NVK_RNN_FIXTURE_BATCH] = {3, 1};
static const float nvk_rnn_fixture_x[NVK_RNN_FIXTURE_TIME *
                                     NVK_RNN_FIXTURE_BATCH *
                                     NVK_RNN_FIXTURE_INPUT] = {
    0.2f, -0.1f, 0.4f, 0.3f, -0.3f, 0.5f,
    0.8f, -0.2f, 0.6f, 0.1f, -0.5f, 0.7f};
static const float nvk_rnn_fixture_hx[NVK_RNN_FIXTURE_BATCH *
                                      NVK_RNN_FIXTURE_HIDDEN] = {
    0.1f, -0.2f, 0.05f, 0.15f};
static const float nvk_rnn_fixture_cx[NVK_RNN_FIXTURE_BATCH *
                                      NVK_RNN_FIXTURE_HIDDEN] = {
    0.2f, -0.1f, 0.03f, 0.4f};
static const float nvk_rnn_fixture_y[NVK_RNN_FIXTURE_TIME *
                                     NVK_RNN_FIXTURE_BATCH *
                                     NVK_RNN_FIXTURE_HIDDEN] = {
    0.0680963802f, -0.0350023318f, 0.0216650816f, 0.097797179f,
    0.0526925643f, -0.0259973529f, -7.5f, -7.5f,
    0.043278481f, -0.0180771225f, -7.5f, -7.5f};
static const float nvk_rnn_fixture_hy[NVK_RNN_FIXTURE_BATCH *
                                      NVK_RNN_FIXTURE_HIDDEN] = {
    0.043278481f, -0.0180771225f, 0.0216650816f, 0.097797179f};
static const float nvk_rnn_fixture_cy[NVK_RNN_FIXTURE_BATCH *
                                      NVK_RNN_FIXTURE_HIDDEN] = {
    0.0866566971f, -0.0349503228f, 0.0432328615f, 0.190364596f};

static inline void nvk_rnn_fixture_make_weights(float *weight_space) {
  const unsigned input_matrix_elements =
      4u * NVK_RNN_FIXTURE_HIDDEN * NVK_RNN_FIXTURE_INPUT;
  const unsigned recurrent_matrix_elements =
      4u * NVK_RNN_FIXTURE_HIDDEN * NVK_RNN_FIXTURE_HIDDEN;
  for (unsigned index = 0; index < input_matrix_elements; ++index)
    weight_space[index] = ((int)index - 7.5f) * 0.015f;
  for (unsigned index = 0; index < recurrent_matrix_elements; ++index)
    weight_space[input_matrix_elements + index] =
        ((int)(index % 9u) - 4) * 0.02f;
  const unsigned bias_offset = input_matrix_elements + recurrent_matrix_elements;
  for (unsigned index = 0; index < 4u * NVK_RNN_FIXTURE_HIDDEN; ++index)
    weight_space[bias_offset + index] = ((int)(index % 5u) - 2) * 0.03f;
  for (unsigned index = 0; index < 4u * NVK_RNN_FIXTURE_HIDDEN; ++index)
    weight_space[bias_offset + 4u * NVK_RNN_FIXTURE_HIDDEN + index] =
        ((int)(index % 3u) - 1) * 0.015f;
}

#endif
