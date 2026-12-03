#ifndef NVK_CUDNN_RNN_TANH_F32_TEST_DATA_H
#define NVK_CUDNN_RNN_TANH_F32_TEST_DATA_H

#include <stdint.h>

#define NVK_RNN_TANH_FIXTURE_TIME 3u
#define NVK_RNN_TANH_FIXTURE_BATCH 2u
#define NVK_RNN_TANH_FIXTURE_INPUT 2u
#define NVK_RNN_TANH_FIXTURE_HIDDEN 2u
#define NVK_RNN_TANH_FIXTURE_WEIGHT_ELEMENTS 12u

static const int32_t nvk_rnn_tanh_fixture_lengths[NVK_RNN_TANH_FIXTURE_BATCH] = {
    3, 1};
static const float nvk_rnn_tanh_fixture_x[
    NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
    NVK_RNN_TANH_FIXTURE_INPUT] = {
    0.2f, -0.1f, -0.3f, 0.4f,
    0.5f, 0.2f, 0.1f, -0.2f,
    -0.4f, 0.3f, 0.9f, 0.8f};
static const float nvk_rnn_tanh_fixture_hx[
    NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN] = {
    0.05f, -0.10f, 0.20f, -0.15f};

/* cuDNN linear IDs 0 and 1: input matrix, recurrent matrix, input bias,
 * recurrent bias. Matrices are [hidden, input-or-hidden] row-major. */
static const float nvk_rnn_tanh_fixture_weights[
    NVK_RNN_TANH_FIXTURE_WEIGHT_ELEMENTS] = {
    0.10f, -0.20f, -0.30f, 0.25f,
    0.40f, -0.10f, 0.20f, 0.30f,
    0.01f, -0.03f,
    -0.02f, 0.04f};
static const float nvk_rnn_tanh_fixture_expected_y[
    NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
    NVK_RNN_TANH_FIXTURE_HIDDEN] = {
    0.05992810353f, -0.09471523629f, -0.02499479297f, 0.1925653986f,
    0.03343030295f, -0.1060289180f, -7.5f, -7.5f,
    -0.08581340977f, 0.1779621392f, -7.5f, -7.5f};
static const float nvk_rnn_tanh_fixture_expected_hy[
    NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN] = {
    -0.08581340977f, 0.1779621392f, -0.02499479297f, 0.1925653986f};

static const float nvk_rnn_tanh_fixture_dy[
    NVK_RNN_TANH_FIXTURE_TIME * NVK_RNN_TANH_FIXTURE_BATCH *
    NVK_RNN_TANH_FIXTURE_HIDDEN] = {
    0.30f, -0.20f, 0.10f, 0.40f,
    -0.70f, 0.50f, 0.60f, -0.30f,
    0.20f, 0.90f, -0.10f, 0.80f};
static const float nvk_rnn_tanh_fixture_dhy[
    NVK_RNN_TANH_FIXTURE_BATCH * NVK_RNN_TANH_FIXTURE_HIDDEN] = {
    0.20f, -0.40f, 0.60f, 0.10f};

#endif
