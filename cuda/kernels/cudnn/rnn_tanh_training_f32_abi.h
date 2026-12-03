#ifndef NVK_CUDNN_RNN_TANH_TRAINING_F32_ABI_H
#define NVK_CUDNN_RNN_TANH_TRAINING_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_MAGIC UINT32_C(0x4e565254)
#define NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_VERSION 1u
#define NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_HEADER_BYTES 64u
#define NVK_CUDNN_RNN_TANH_TRAINING_PHASE_FORWARD_READY 1u
#define NVK_CUDNN_RNN_TANH_TRAINING_PHASE_BACKWARD_DATA_READY 2u
#define NVK_CUDNN_RNN_TANH_TRAINING_KERNEL_INIT \
  "nvk_cudnn_rnn_tanh_training_init_f32_v1"
#define NVK_CUDNN_RNN_TANH_TRAINING_KERNEL_STEP \
  "nvk_cudnn_rnn_tanh_training_step_f32_v1"
#define NVK_CUDNN_RNN_TANH_TRAINING_KERNEL_LENGTHS \
  "nvk_cudnn_rnn_tanh_training_lengths_f32_v1"
#define NVK_CUDNN_RNN_TANH_TRAINING_KERNEL_LENGTHS_FULL \
  "nvk_cudnn_rnn_tanh_training_lengths_full_f32_v1"
#define NVK_CUDNN_RNN_TANH_BACKWARD_KERNEL_DELTA \
  "nvk_cudnn_rnn_tanh_backward_delta_f32_v1"
#define NVK_CUDNN_RNN_TANH_BACKWARD_KERNEL_DX \
  "nvk_cudnn_rnn_tanh_backward_dx_f32_v1"
#define NVK_CUDNN_RNN_TANH_BACKWARD_KERNEL_DHX \
  "nvk_cudnn_rnn_tanh_backward_dhx_f32_v1"
#define NVK_CUDNN_RNN_TANH_BACKWARD_KERNEL_DWEIGHTS \
  "nvk_cudnn_rnn_tanh_backward_weights_f32_v1"

/* Offsets are relative to the reserve base. Sequence lengths are copied from
 * devSeqLengths during training forward (or filled with max_sequence_length
 * when it is NULL). Both tensor areas are FP32 [time,batch,hidden]. */
typedef struct nvk_cudnn_rnn_tanh_training_reserve_v1 {
  uint32_t magic;
  uint32_t version;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t phase;
  uint32_t reserved0;
  uint64_t sequence_lengths_offset;
  uint64_t hidden_values_offset;
  uint64_t hidden_deltas_offset;
  uint64_t total_bytes;
} nvk_cudnn_rnn_tanh_training_reserve_v1;

typedef struct nvk_cudnn_rnn_tanh_training_init_f32_params {
  uint64_t reserve_space;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint64_t sequence_lengths_offset;
  uint64_t hidden_values_offset;
  uint64_t hidden_deltas_offset;
  uint64_t total_bytes;
} nvk_cudnn_rnn_tanh_training_init_f32_params;

typedef struct nvk_cudnn_rnn_tanh_training_lengths_f32_params {
  uint64_t reserve_space;
  uint64_t device_sequence_lengths;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint64_t sequence_lengths_offset;
} nvk_cudnn_rnn_tanh_training_lengths_f32_params;

typedef struct nvk_cudnn_rnn_tanh_training_step_f32_params {
  uint64_t x;
  uint64_t y;
  uint64_t weight_space;
  uint64_t device_sequence_lengths;
  uint64_t initial_hidden;
  uint64_t hy;
  uint64_t reserve_space;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t hy_batch_stride;
  uint32_t hy_hidden_stride;
  float padding_fill;
} nvk_cudnn_rnn_tanh_training_step_f32_params;

typedef struct nvk_cudnn_rnn_tanh_backward_delta_f32_params {
  uint64_t dy;
  uint64_t weight_space;
  uint64_t reserve_space;
  uint64_t dhy;
  uint64_t dhx;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t dhy_batch_stride;
  uint32_t dhy_hidden_stride;
  uint32_t dhx_batch_stride;
  uint32_t dhx_hidden_stride;
} nvk_cudnn_rnn_tanh_backward_delta_f32_params;

typedef struct nvk_cudnn_rnn_tanh_backward_dx_f32_params {
  uint64_t dx;
  uint64_t weight_space;
  uint64_t reserve_space;
  uint32_t time;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
} nvk_cudnn_rnn_tanh_backward_dx_f32_params;

typedef struct nvk_cudnn_rnn_tanh_backward_dhx_f32_params {
  uint64_t weight_space;
  uint64_t reserve_space;
  uint64_t dhy;
  uint64_t dhx;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t dhy_batch_stride;
  uint32_t dhy_hidden_stride;
  uint32_t dhx_batch_stride;
  uint32_t dhx_hidden_stride;
} nvk_cudnn_rnn_tanh_backward_dhx_f32_params;

typedef struct nvk_cudnn_rnn_tanh_backward_weights_f32_params {
  uint64_t x;
  uint64_t hx;
  uint64_t reserve_space;
  uint64_t dweight_space;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t hx_batch_stride;
  uint32_t hx_hidden_stride;
  uint32_t add_grad;
} nvk_cudnn_rnn_tanh_backward_weights_f32_params;

static inline int nvk_cudnn_rnn_tanh_training_reserve_layout(
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size,
    nvk_cudnn_rnn_tanh_training_reserve_v1 *layout) {
  if (!max_sequence_length || !batch_size || !input_size || !hidden_size ||
      !layout)
    return -1;
  const uint64_t t = max_sequence_length;
  const uint64_t b = batch_size;
  const uint64_t h = hidden_size;
  if (b > UINT64_MAX / t || t * b > UINT64_MAX / h ||
      t * b * h > UINT64_MAX / (2u * sizeof(float)))
    return -1;
  const uint64_t lengths_offset =
      NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_HEADER_BYTES;
  const uint64_t lengths_bytes = b * sizeof(int32_t);
  const uint64_t hidden_offset =
      (lengths_offset + lengths_bytes + 7u) & ~UINT64_C(7);
  const uint64_t state_bytes = t * b * h * sizeof(float);
  const uint64_t delta_offset = hidden_offset + state_bytes;
  const uint64_t total_bytes = delta_offset + state_bytes;
  if (total_bytes > SIZE_MAX)
    return -1;

  layout->magic = NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_MAGIC;
  layout->version = NVK_CUDNN_RNN_TANH_TRAINING_RESERVE_VERSION;
  layout->max_sequence_length = max_sequence_length;
  layout->batch_size = batch_size;
  layout->input_size = input_size;
  layout->hidden_size = hidden_size;
  layout->phase = NVK_CUDNN_RNN_TANH_TRAINING_PHASE_FORWARD_READY;
  layout->reserved0 = 0;
  layout->sequence_lengths_offset = lengths_offset;
  layout->hidden_values_offset = hidden_offset;
  layout->hidden_deltas_offset = delta_offset;
  layout->total_bytes = total_bytes;
  return 0;
}

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_rnn_tanh_training_reserve_v1) == 64,
              "TANH training reserve header size");
static_assert(offsetof(nvk_cudnn_rnn_tanh_training_reserve_v1,
                       sequence_lengths_offset) == 32,
              "TANH training reserve offsets ABI");
static_assert(offsetof(nvk_cudnn_rnn_tanh_training_reserve_v1,
                       total_bytes) == 56,
              "TANH training reserve total size ABI");
static_assert(sizeof(nvk_cudnn_rnn_tanh_training_init_f32_params) == 56,
              "TANH training init parameter ABI size");
static_assert(sizeof(nvk_cudnn_rnn_tanh_training_lengths_f32_params) == 32,
              "TANH training lengths parameter ABI size");
static_assert(sizeof(nvk_cudnn_rnn_tanh_training_step_f32_params) == 88,
              "TANH training step parameter ABI size");
static_assert(sizeof(nvk_cudnn_rnn_tanh_backward_delta_f32_params) == 80,
              "TANH backward delta parameter ABI size");
static_assert(sizeof(nvk_cudnn_rnn_tanh_backward_dx_f32_params) == 48,
              "TANH backward dx parameter ABI size");
static_assert(sizeof(nvk_cudnn_rnn_tanh_backward_dhx_f32_params) == 64,
              "TANH backward dhx parameter ABI size");
static_assert(sizeof(nvk_cudnn_rnn_tanh_backward_weights_f32_params) == 64,
              "TANH backward weights parameter ABI size");
#else
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_training_reserve_v1) == 64,
               "TANH training reserve header size");
_Static_assert(offsetof(nvk_cudnn_rnn_tanh_training_reserve_v1,
                        sequence_lengths_offset) == 32,
               "TANH training reserve offsets ABI");
_Static_assert(offsetof(nvk_cudnn_rnn_tanh_training_reserve_v1,
                        total_bytes) == 56,
               "TANH training reserve total size ABI");
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_training_init_f32_params) == 56,
               "TANH training init parameter ABI size");
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_training_lengths_f32_params) == 32,
               "TANH training lengths parameter ABI size");
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_training_step_f32_params) == 88,
               "TANH training step parameter ABI size");
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_backward_delta_f32_params) == 80,
               "TANH backward delta parameter ABI size");
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_backward_dx_f32_params) == 48,
               "TANH backward dx parameter ABI size");
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_backward_dhx_f32_params) == 64,
               "TANH backward dhx parameter ABI size");
_Static_assert(sizeof(nvk_cudnn_rnn_tanh_backward_weights_f32_params) == 64,
               "TANH backward weights parameter ABI size");
#endif

#endif
