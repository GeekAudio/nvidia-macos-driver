#include "cudnn_rnn_lstm_backward_f32_oracle.h"
#include "cudnn_rnn_lstm_f32_test_data.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  TEST_INPUT_COUNT = NVK_RNN_FIXTURE_TIME * NVK_RNN_FIXTURE_BATCH *
                     NVK_RNN_FIXTURE_INPUT,
  TEST_STATE_COUNT = NVK_RNN_FIXTURE_BATCH * NVK_RNN_FIXTURE_HIDDEN,
  TEST_GATE_COUNT = NVK_RNN_FIXTURE_TIME * NVK_RNN_FIXTURE_BATCH * 4 *
                    NVK_RNN_FIXTURE_HIDDEN,
  TEST_RESERVE_BYTES = 64 + TEST_GATE_COUNT * (int)sizeof(float) * 2 +
                       NVK_RNN_FIXTURE_TIME * NVK_RNN_FIXTURE_BATCH *
                           NVK_RNN_FIXTURE_HIDDEN * (int)sizeof(float)
};

static int near(float actual, float expected, float absolute_tolerance,
                float relative_tolerance) {
  const float difference = fabsf(actual - expected);
  return difference <= absolute_tolerance +
                            relative_tolerance * fabsf(expected)
             ? 0
             : -1;
}

static int make_reserve(float *x, float *weights, const float *hx,
                        const float *cx, float *y, float *hy, float *cy,
                        void *reserve) {
  return nvk_cudnn_rnn_lstm_training_f32_cpu_oracle(
      x, weights, nvk_rnn_fixture_lengths, hx, cx, NVK_RNN_FIXTURE_TIME,
      NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT, NVK_RNN_FIXTURE_HIDDEN, 0,
      -7.5f, y, hy, cy, reserve, TEST_RESERVE_BYTES);
}

static float loss(float *x, float *weights, float *hx, float *cx,
                  const float *dy, const float *dhy, const float *dcy) {
  float y[TEST_INPUT_COUNT];
  float hy[TEST_STATE_COUNT];
  float cy[TEST_STATE_COUNT];
  unsigned char reserve[TEST_RESERVE_BYTES];
  if (make_reserve(x, weights, hx, cx, y, hy, cy, reserve) != 0)
    return NAN;
  float value = 0.0f;
  for (size_t index = 0; index < TEST_GATE_COUNT / 4; ++index)
    value += y[index] * dy[index];
  for (size_t index = 0; index < TEST_STATE_COUNT; ++index)
    value += hy[index] * dhy[index] + cy[index] * dcy[index];
  return value;
}

static int check_gradient(const char *name, float analytic, float numeric) {
  if (near(analytic, numeric, 3.5e-4f, 2.0e-3f) == 0)
    return 0;
  fprintf(stderr, "%s analytic %.9g numeric %.9g\n", name, analytic,
          numeric);
  return -1;
}

int main(void) {
  float weights[NVK_RNN_FIXTURE_WEIGHT_ELEMENTS];
  nvk_rnn_fixture_make_weights(weights);
  float x[TEST_INPUT_COUNT];
  float hx[TEST_STATE_COUNT];
  float cx[TEST_STATE_COUNT];
  memcpy(x, nvk_rnn_fixture_x, sizeof(x));
  memcpy(hx, nvk_rnn_fixture_hx, sizeof(hx));
  memcpy(cx, nvk_rnn_fixture_cx, sizeof(cx));
  const float dy[TEST_GATE_COUNT / 4] = {
      0.11f, -0.07f, 0.03f, 0.09f, -0.12f, 0.04f,
      0.08f, 0.02f, -0.05f, 0.13f, -0.06f, 0.07f};
  const float dhy[TEST_STATE_COUNT] = {0.17f, -0.09f, 0.04f, 0.12f};
  const float dcy[TEST_STATE_COUNT] = {-0.08f, 0.15f, 0.03f, -0.11f};
  float y[TEST_INPUT_COUNT];
  float hy[TEST_STATE_COUNT];
  float cy[TEST_STATE_COUNT];
  float dx[TEST_INPUT_COUNT];
  float dhx[TEST_STATE_COUNT];
  float dcx[TEST_STATE_COUNT];
  float dweights[NVK_RNN_FIXTURE_WEIGHT_ELEMENTS];
  unsigned char reserve[TEST_RESERVE_BYTES];

  size_t queried_reserve_bytes = 0;
  if (nvk_cudnn_rnn_lstm_training_f32_reserve_size(
          NVK_RNN_FIXTURE_TIME, NVK_RNN_FIXTURE_BATCH,
          NVK_RNN_FIXTURE_INPUT, NVK_RNN_FIXTURE_HIDDEN,
          &queried_reserve_bytes) != 0 ||
      queried_reserve_bytes != sizeof(reserve) ||
      nvk_cudnn_rnn_lstm_training_reserve_layout(
          NVK_RNN_FIXTURE_TIME, NVK_RNN_FIXTURE_BATCH,
          NVK_RNN_FIXTURE_INPUT, NVK_RNN_FIXTURE_HIDDEN,
          (nvk_cudnn_rnn_lstm_training_reserve_v1 *)reserve) != 0) {
    fputs("reserve size/layout contract failed\n", stderr);
    return 1;
  }
  const nvk_cudnn_rnn_lstm_training_reserve_v1 *header =
      (const nvk_cudnn_rnn_lstm_training_reserve_v1 *)reserve;
  if (header->gate_values_offset != 64u || header->cell_values_offset != 256u ||
      header->gate_deltas_offset != 304u || header->total_bytes != 496u) {
    fputs("reserve offsets do not match the shared 64-byte ABI\n", stderr);
    return 1;
  }
  const int32_t invalid_lengths[NVK_RNN_FIXTURE_BATCH] = {
      NVK_RNN_FIXTURE_TIME + 1, NVK_RNN_FIXTURE_BATCH};
  if (nvk_cudnn_rnn_lstm_training_f32_cpu_oracle(
          x, weights, nvk_rnn_fixture_lengths, hx, cx, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, 1, -7.5f, y, hy, cy, reserve,
          sizeof(reserve)) != -1 ||
      nvk_cudnn_rnn_lstm_training_f32_cpu_oracle(
          x, weights, invalid_lengths, hx, cx, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, 0, -7.5f, y, hy, cy, reserve,
          sizeof(reserve)) != -1 ||
      nvk_cudnn_rnn_lstm_training_f32_cpu_oracle(
          x, weights, nvk_rnn_fixture_lengths, hx, cx, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, 0, -7.5f, y, hy, cy, reserve,
          sizeof(reserve) - 1u) != -1) {
    fputs("unsupported training layout/length/reserve was accepted\n", stderr);
    return 1;
  }
  nvk_cudnn_rnn_lstm_training_workspace_v1 workspace_layout;
  size_t workspace_bytes = 0;
  if (nvk_cudnn_rnn_lstm_training_workspace_layout(
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_HIDDEN,
          &workspace_layout) != 0 ||
      nvk_cudnn_rnn_lstm_training_workspace_size(
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_HIDDEN,
          &workspace_bytes) != 0 ||
      workspace_layout.forward_cell_offset != 0u ||
      workspace_layout.forward_cell_bytes != 16u ||
      workspace_layout.dh_initial_offset != 0u ||
      workspace_layout.dh_previous_offset != 16u ||
      workspace_layout.dc_initial_offset != 32u ||
      workspace_layout.dc_previous_offset != 48u ||
      workspace_layout.total_bytes != 64u || workspace_bytes != 64u) {
    fputs("training workspace offsets or size do not match the shared ABI\n",
          stderr);
    return 1;
  }

  if (make_reserve(x, weights, hx, cx, y, hy, cy, reserve) != 0) {
    fputs("training forward oracle failed\n", stderr);
    return 1;
  }
  for (size_t index = 0; index < TEST_INPUT_COUNT; ++index) {
    if (near(y[index], nvk_rnn_fixture_y[index], 2.0e-7f, 2.0e-6f) != 0) {
      fprintf(stderr, "training reserve forward y[%zu] mismatch\n", index);
      return 1;
    }
  }
  for (size_t index = 0; index < TEST_STATE_COUNT; ++index) {
    if (near(hy[index], nvk_rnn_fixture_hy[index], 2.0e-7f, 2.0e-6f) != 0 ||
        near(cy[index], nvk_rnn_fixture_cy[index], 2.0e-7f, 2.0e-6f) != 0) {
      fprintf(stderr, "training reserve final state[%zu] mismatch\n", index);
      return 1;
    }
  }

  memset(dweights, 0, sizeof(dweights));
  if (nvk_cudnn_rnn_lstm_backward_weights_f32_cpu_oracle(
          x, y, hx, nvk_rnn_fixture_lengths, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, NVK_RNN_FIXTURE_HIDDEN, 1, 0, reserve,
          sizeof(reserve), NVK_CUDNN_RNN_LSTM_WGRAD_SET, dweights) != -2) {
    fputs("wgrad accepted reserve before backward-data completion\n", stderr);
    return 1;
  }
  if (nvk_cudnn_rnn_lstm_backward_weights_f32_cpu_oracle(
          x, y, hx, nvk_rnn_fixture_lengths, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, NVK_RNN_FIXTURE_HIDDEN, 1, 0, reserve,
          sizeof(reserve), 9u, dweights) != -1) {
    fputs("unsupported wgrad mode was accepted\n", stderr);
    return 1;
  }
  if (nvk_cudnn_rnn_lstm_backward_data_f32_cpu_oracle(
          dy, dhy, dcy, cx, weights, nvk_rnn_fixture_lengths,
          NVK_RNN_FIXTURE_TIME, NVK_RNN_FIXTURE_BATCH,
          NVK_RNN_FIXTURE_INPUT, NVK_RNN_FIXTURE_HIDDEN, 0, reserve,
          sizeof(reserve), dx, dhx, dcx) != 0 ||
      nvk_cudnn_rnn_lstm_backward_weights_f32_cpu_oracle(
          x, y, hx, nvk_rnn_fixture_lengths, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, NVK_RNN_FIXTURE_HIDDEN, 1, 0, reserve,
          sizeof(reserve), NVK_CUDNN_RNN_LSTM_WGRAD_SET, dweights) != 0) {
    fputs("backward-data/wgrad oracle failed\n", stderr);
    return 1;
  }
  if (nvk_cudnn_rnn_lstm_training_phase(header->format_flags) !=
      NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_BACKWARD_DATA_READY) {
    fputs("backward-data did not mark reserve ready for wgrad\n", stderr);
    return 1;
  }

  float x_work[TEST_INPUT_COUNT];
  memcpy(x_work, x, sizeof(x_work));
  for (size_t index = 0; index < TEST_INPUT_COUNT; ++index) {
    const float original = x_work[index];
    const float step = 1.0e-3f;
    x_work[index] = original + step;
    const float plus = loss(x_work, weights, hx, cx, dy, dhy, dcy);
    x_work[index] = original - step;
    const float minus = loss(x_work, weights, hx, cx, dy, dhy, dcy);
    x_work[index] = original;
    if (check_gradient("dx", dx[index], (plus - minus) / (2.0f * step)) != 0)
      return 1;
  }

  float weights_work[NVK_RNN_FIXTURE_WEIGHT_ELEMENTS];
  memcpy(weights_work, weights, sizeof(weights_work));
  for (size_t index = 0; index < NVK_RNN_FIXTURE_WEIGHT_ELEMENTS; ++index) {
    const float original = weights_work[index];
    const float step = 1.0e-3f;
    weights_work[index] = original + step;
    const float plus = loss(x, weights_work, hx, cx, dy, dhy, dcy);
    weights_work[index] = original - step;
    const float minus = loss(x, weights_work, hx, cx, dy, dhy, dcy);
    weights_work[index] = original;
    if (check_gradient("dweight", dweights[index],
                       (plus - minus) / (2.0f * step)) != 0)
      return 1;
  }

  float hx_work[TEST_STATE_COUNT];
  memcpy(hx_work, hx, sizeof(hx_work));
  for (size_t index = 0; index < TEST_STATE_COUNT; ++index) {
    const float original = hx_work[index];
    const float step = 1.0e-3f;
    hx_work[index] = original + step;
    const float plus = loss(x, weights, hx_work, cx, dy, dhy, dcy);
    hx_work[index] = original - step;
    const float minus = loss(x, weights, hx_work, cx, dy, dhy, dcy);
    hx_work[index] = original;
    if (check_gradient("dhx", dhx[index],
                       (plus - minus) / (2.0f * step)) != 0)
      return 1;
  }
  float cx_work[TEST_STATE_COUNT];
  memcpy(cx_work, cx, sizeof(cx_work));
  for (size_t index = 0; index < TEST_STATE_COUNT; ++index) {
    const float original = cx_work[index];
    const float step = 1.0e-3f;
    cx_work[index] = original + step;
    const float plus = loss(x, weights, hx, cx_work, dy, dhy, dcy);
    cx_work[index] = original - step;
    const float minus = loss(x, weights, hx, cx_work, dy, dhy, dcy);
    cx_work[index] = original;
    if (check_gradient("dcx", dcx[index],
                       (plus - minus) / (2.0f * step)) != 0)
      return 1;
  }

  float accumulated[NVK_RNN_FIXTURE_WEIGHT_ELEMENTS];
  for (size_t index = 0; index < NVK_RNN_FIXTURE_WEIGHT_ELEMENTS; ++index)
    accumulated[index] = 0.25f;
  if (make_reserve(x, weights, hx, cx, y, hy, cy, reserve) != 0 ||
      nvk_cudnn_rnn_lstm_backward_data_f32_cpu_oracle(
          dy, dhy, dcy, cx, weights, nvk_rnn_fixture_lengths,
          NVK_RNN_FIXTURE_TIME, NVK_RNN_FIXTURE_BATCH,
          NVK_RNN_FIXTURE_INPUT, NVK_RNN_FIXTURE_HIDDEN, 0, reserve,
          sizeof(reserve), dx, dhx, dcx) != 0 ||
      nvk_cudnn_rnn_lstm_backward_weights_f32_cpu_oracle(
          x, y, hx, nvk_rnn_fixture_lengths, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, NVK_RNN_FIXTURE_HIDDEN, 1, 0, reserve,
          sizeof(reserve), NVK_CUDNN_RNN_LSTM_WGRAD_ADD, accumulated) != 0) {
    fputs("wgrad ADD oracle failed\n", stderr);
    return 1;
  }
  for (size_t index = 0; index < NVK_RNN_FIXTURE_WEIGHT_ELEMENTS; ++index) {
    if (near(accumulated[index], dweights[index] + 0.25f, 1.0e-7f,
             1.0e-6f) != 0) {
      fprintf(stderr, "wgrad ADD failed at weight[%zu]\n", index);
      return 1;
    }
  }

  puts("cuDNN RNN FP32 LSTM training reserve and backward CPU oracle passed");
  return 0;
}
