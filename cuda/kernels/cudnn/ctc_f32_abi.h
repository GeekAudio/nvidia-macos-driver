#ifndef NVK_CUDNN_CTC_F32_ABI_H
#define NVK_CUDNN_CTC_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_CTC_PREPROCESS_BLOCK 128u
#define NVK_CUDNN_CTC_MAX_TIME 65535u
#define NVK_CUDNN_CTC_MAX_BATCH 65535u
#define NVK_CUDNN_CTC_MAX_ALPHABET 1048576u
#define NVK_CUDNN_CTC_MAX_LABEL_LENGTH 2047u

typedef struct nvk_cudnn_ctc_preprocess_params {
  uint64_t probs;
  uint64_t log_probs;
  uint32_t time_steps;
  uint32_t batch_size;
  uint32_t alphabet_size;
  uint32_t normalization;
} nvk_cudnn_ctc_preprocess_params;

typedef struct nvk_cudnn_ctc_loss_params {
  uint64_t log_probs;
  uint64_t alpha;
  uint64_t beta;
  uint64_t labels;
  uint64_t label_lengths;
  uint64_t input_lengths;
  uint64_t costs;
  uint64_t gradients;
  uint32_t time_steps;
  uint32_t batch_size;
  uint32_t alphabet_size;
  uint32_t max_label_length;
  uint32_t label_capacity;
  uint32_t normalization;
  uint32_t gradient_mode;
  uint32_t write_gradients;
} nvk_cudnn_ctc_loss_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_ctc_preprocess_params) == 32,
              "CTC preprocess parameter ABI size");
static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, probs) == 0,
              "CTC preprocess probs ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, log_probs) == 8,
              "CTC preprocess log-probs ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, time_steps) == 16,
              "CTC preprocess time ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, batch_size) == 20,
              "CTC preprocess batch ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, alphabet_size) == 24,
              "CTC preprocess alphabet ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, normalization) == 28,
              "CTC preprocess normalization ABI offset");
static_assert(sizeof(nvk_cudnn_ctc_loss_params) == 96,
              "CTC loss parameter ABI size");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, log_probs) == 0,
              "CTC loss log-probs ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, alpha) == 8,
              "CTC loss alpha ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, beta) == 16,
              "CTC loss beta ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, labels) == 24,
              "CTC loss labels ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, label_lengths) == 32,
              "CTC loss label-lengths ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, input_lengths) == 40,
              "CTC loss input-lengths ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, costs) == 48,
              "CTC loss costs ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, gradients) == 56,
              "CTC loss gradients ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, time_steps) == 64,
              "CTC loss dimensions ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, batch_size) == 68,
              "CTC loss batch ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, alphabet_size) == 72,
              "CTC loss alphabet ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, max_label_length) == 76,
              "CTC loss maximum label ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, label_capacity) == 80,
              "CTC loss label capacity ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, normalization) == 84,
              "CTC loss normalization ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, gradient_mode) == 88,
              "CTC loss gradient mode ABI offset");
static_assert(offsetof(nvk_cudnn_ctc_loss_params, write_gradients) == 92,
              "CTC loss gradient flag ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_ctc_preprocess_params) == 32,
               "CTC preprocess parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, probs) == 0,
               "CTC preprocess probs ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, log_probs) == 8,
               "CTC preprocess log-probs ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, time_steps) == 16,
               "CTC preprocess time ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, batch_size) == 20,
               "CTC preprocess batch ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, alphabet_size) == 24,
               "CTC preprocess alphabet ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_preprocess_params, normalization) == 28,
               "CTC preprocess normalization ABI offset");
_Static_assert(sizeof(nvk_cudnn_ctc_loss_params) == 96,
               "CTC loss parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, log_probs) == 0,
               "CTC loss log-probs ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, alpha) == 8,
               "CTC loss alpha ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, beta) == 16,
               "CTC loss beta ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, labels) == 24,
               "CTC loss labels ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, label_lengths) == 32,
               "CTC loss label-lengths ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, input_lengths) == 40,
               "CTC loss input-lengths ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, costs) == 48,
               "CTC loss costs ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, gradients) == 56,
               "CTC loss gradients ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, time_steps) == 64,
               "CTC loss dimensions ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, batch_size) == 68,
               "CTC loss batch ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, alphabet_size) == 72,
               "CTC loss alphabet ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, max_label_length) == 76,
               "CTC loss maximum label ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, label_capacity) == 80,
               "CTC loss label capacity ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, normalization) == 84,
               "CTC loss normalization ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, gradient_mode) == 88,
               "CTC loss gradient mode ABI offset");
_Static_assert(offsetof(nvk_cudnn_ctc_loss_params, write_gradients) == 92,
               "CTC loss gradient flag ABI offset");
#endif

#endif
