#include "cudnn_rnn_lstm_f32_oracle.h"
#include "cudnn_rnn_lstm_f32_test_data.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void check_close(const char *name, const float *actual,
                        const float *expected, size_t count,
                        float tolerance) {
  for (size_t index = 0; index < count; ++index) {
    const float difference = fabsf(actual[index] - expected[index]);
    if (difference > tolerance * (1.0f + fabsf(expected[index]))) {
      fprintf(stderr, "%s[%zu]=%.9g expected %.9g\n", name, index,
              actual[index], expected[index]);
      exit(1);
    }
  }
}

int main(void) {
  float weight_space[NVK_RNN_FIXTURE_WEIGHT_ELEMENTS];
  float sequence_major_y[NVK_RNN_FIXTURE_TIME * NVK_RNN_FIXTURE_BATCH *
                         NVK_RNN_FIXTURE_HIDDEN];
  float sequence_major_hy[NVK_RNN_FIXTURE_BATCH * NVK_RNN_FIXTURE_HIDDEN];
  float sequence_major_cy[NVK_RNN_FIXTURE_BATCH * NVK_RNN_FIXTURE_HIDDEN];
  nvk_rnn_fixture_make_weights(weight_space);
  if (nvk_cudnn_rnn_lstm_f32_cpu_oracle(
          nvk_rnn_fixture_x, weight_space, nvk_rnn_fixture_lengths,
          nvk_rnn_fixture_hx, nvk_rnn_fixture_cx, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, 0, -7.5f, sequence_major_y,
          sequence_major_hy, sequence_major_cy) != 0) {
    fputs("sequence-major CPU oracle rejected the fixture\n", stderr);
    return 1;
  }
  check_close("sequence-major y", sequence_major_y, nvk_rnn_fixture_y,
              sizeof(sequence_major_y) / sizeof(sequence_major_y[0]), 2.0e-6f);
  check_close("sequence-major hy", sequence_major_hy, nvk_rnn_fixture_hy,
              sizeof(sequence_major_hy) / sizeof(sequence_major_hy[0]),
              2.0e-6f);
  check_close("sequence-major cy", sequence_major_cy, nvk_rnn_fixture_cy,
              sizeof(sequence_major_cy) / sizeof(sequence_major_cy[0]),
              2.0e-6f);

  if (nvk_cudnn_rnn_lstm_f32_cpu_oracle(
          nvk_rnn_fixture_x, weight_space, nvk_rnn_fixture_lengths,
          nvk_rnn_fixture_hx, nvk_rnn_fixture_cx, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, 1, -7.5f, sequence_major_y,
          sequence_major_hy, sequence_major_cy) == 0) {
    fputs("CPU oracle accepted unsupported packed layout\n", stderr);
    return 1;
  }
  if (nvk_cudnn_rnn_lstm_f32_cpu_oracle(
          nvk_rnn_fixture_x, weight_space, nvk_rnn_fixture_lengths,
          nvk_rnn_fixture_hx, nvk_rnn_fixture_cx, NVK_RNN_FIXTURE_TIME,
          NVK_RNN_FIXTURE_BATCH, NVK_RNN_FIXTURE_INPUT,
          NVK_RNN_FIXTURE_HIDDEN, 2, -7.5f, sequence_major_y,
          sequence_major_hy, sequence_major_cy) == 0) {
    fputs("CPU oracle accepted unsupported batch-major layout\n", stderr);
    return 1;
  }
  puts("cuDNN RNN LSTM FP32 CPU oracle fixtures passed");
  return 0;
}
