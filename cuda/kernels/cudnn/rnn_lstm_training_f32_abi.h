#ifndef NVK_CUDNN_RNN_LSTM_TRAINING_F32_ABI_H
#define NVK_CUDNN_RNN_LSTM_TRAINING_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_MAGIC UINT32_C(0x4e56524e)
#define NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_VERSION 1u
#define NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_HEADER_BYTES 64u

#define NVK_CUDNN_RNN_LSTM_TRAINING_LAYOUT_SEQ_MAJOR_UNPACKED 0u
#define NVK_CUDNN_RNN_LSTM_TRAINING_GATE_ORDER_IFGO 0u

#define NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_LAYOUT_MASK UINT32_C(0x000000ff)
#define NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_GATE_SHIFT 8u
#define NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_GATE_MASK UINT32_C(0x0000ff00)
#define NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_SHIFT 16u
#define NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_MASK UINT32_C(0x00ff0000)
#define NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_FORWARD_READY 1u
#define NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_BACKWARD_DATA_READY 2u

/* Offsets are byte offsets from this header. The three tensor regions are
 * contiguous FP32 [time,batch,gate,hidden], [time,batch,hidden], and
 * [time,batch,gate,hidden] respectively. Padded timesteps carry zero gates,
 * the unchanged cell state, and zero gate deltas. */
typedef struct nvk_cudnn_rnn_lstm_training_reserve_v1 {
  uint32_t magic;
  uint32_t version;
  uint32_t max_sequence_length;
  uint32_t batch_size;
  uint32_t input_size;
  uint32_t hidden_size;
  uint32_t format_flags;
  uint32_t reserved0;
  uint64_t gate_values_offset;
  uint64_t cell_values_offset;
  uint64_t gate_deltas_offset;
  uint64_t total_bytes;
} nvk_cudnn_rnn_lstm_training_reserve_v1;

/* Training forward uses the first batch*hidden FP32 values as cell scratch.
 * Backward data then uses the same allocation as four contiguous state
 * vectors: dh_initial, dh_previous, dc_initial, dc_previous. */
typedef struct nvk_cudnn_rnn_lstm_training_workspace_v1 {
  uint64_t forward_cell_offset;
  uint64_t forward_cell_bytes;
  uint64_t dh_initial_offset;
  uint64_t dh_previous_offset;
  uint64_t dc_initial_offset;
  uint64_t dc_previous_offset;
  uint64_t total_bytes;
} nvk_cudnn_rnn_lstm_training_workspace_v1;

static inline int nvk_cudnn_rnn_lstm_training_workspace_layout(
    uint32_t batch_size, uint32_t hidden_size,
    nvk_cudnn_rnn_lstm_training_workspace_v1 *layout) {
  if (!batch_size || !hidden_size || !layout)
    return -1;
  const uint64_t batch = batch_size;
  const uint64_t hidden = hidden_size;
  if (batch > UINT64_MAX / hidden ||
      batch * hidden > UINT64_MAX / sizeof(float) ||
      batch * hidden * sizeof(float) > UINT64_MAX / 4u)
    return -1;
  const uint64_t one_state_bytes = batch * hidden * sizeof(float);
  layout->forward_cell_offset = 0;
  layout->forward_cell_bytes = one_state_bytes;
  layout->dh_initial_offset = 0;
  layout->dh_previous_offset = one_state_bytes;
  layout->dc_initial_offset = one_state_bytes * 2u;
  layout->dc_previous_offset = one_state_bytes * 3u;
  layout->total_bytes = one_state_bytes * 4u;
  return layout->total_bytes <= SIZE_MAX ? 0 : -1;
}

static inline int nvk_cudnn_rnn_lstm_training_workspace_size(
    uint32_t batch_size, uint32_t hidden_size, size_t *size_out) {
  nvk_cudnn_rnn_lstm_training_workspace_v1 layout;
  if (!size_out ||
      nvk_cudnn_rnn_lstm_training_workspace_layout(batch_size, hidden_size,
                                                    &layout) != 0)
    return -1;
  *size_out = (size_t)layout.total_bytes;
  return 0;
}

static inline uint32_t nvk_cudnn_rnn_lstm_training_format(
    uint32_t layout, uint32_t gate_order, uint32_t phase) {
  return (layout & NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_LAYOUT_MASK) |
         ((gate_order << NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_GATE_SHIFT) &
          NVK_CUDNN_RNN_LSTM_TRAINING_FORMAT_GATE_MASK) |
         ((phase << NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_SHIFT) &
          NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_MASK);
}

static inline uint32_t nvk_cudnn_rnn_lstm_training_phase(
    uint32_t format_flags) {
  return (format_flags & NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_MASK) >>
         NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_SHIFT;
}

static inline int nvk_cudnn_rnn_lstm_training_reserve_layout(
    uint32_t max_sequence_length, uint32_t batch_size, uint32_t input_size,
    uint32_t hidden_size, nvk_cudnn_rnn_lstm_training_reserve_v1 *layout) {
  if (!max_sequence_length || !batch_size || !input_size || !hidden_size ||
      !layout)
    return -1;

  const uint64_t t = max_sequence_length;
  const uint64_t b = batch_size;
  const uint64_t h = hidden_size;
  if (b > UINT64_MAX / t || t * b > UINT64_MAX / h)
    return -1;
  const uint64_t state_elements = t * b * h;
  if (state_elements > (UINT64_MAX -
                        NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_HEADER_BYTES) /
                           (9u * sizeof(float)))
    return -1;
  const uint64_t state_bytes = state_elements * sizeof(float);
  const uint64_t gates_bytes = state_bytes * 4u;
  const uint64_t gate_values_offset =
      NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_HEADER_BYTES;
  const uint64_t cell_values_offset = gate_values_offset + gates_bytes;
  const uint64_t gate_deltas_offset = cell_values_offset + state_bytes;
  const uint64_t total_bytes = gate_deltas_offset + gates_bytes;
  if (total_bytes > SIZE_MAX)
    return -1;

  layout->magic = NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_MAGIC;
  layout->version = NVK_CUDNN_RNN_LSTM_TRAINING_RESERVE_VERSION;
  layout->max_sequence_length = max_sequence_length;
  layout->batch_size = batch_size;
  layout->input_size = input_size;
  layout->hidden_size = hidden_size;
  layout->format_flags = nvk_cudnn_rnn_lstm_training_format(
      NVK_CUDNN_RNN_LSTM_TRAINING_LAYOUT_SEQ_MAJOR_UNPACKED,
      NVK_CUDNN_RNN_LSTM_TRAINING_GATE_ORDER_IFGO,
      NVK_CUDNN_RNN_LSTM_TRAINING_PHASE_FORWARD_READY);
  layout->reserved0 = 0;
  layout->gate_values_offset = gate_values_offset;
  layout->cell_values_offset = cell_values_offset;
  layout->gate_deltas_offset = gate_deltas_offset;
  layout->total_bytes = total_bytes;
  return 0;
}

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_rnn_lstm_training_reserve_v1) == 64,
              "RNN training reserve header size");
static_assert(offsetof(nvk_cudnn_rnn_lstm_training_reserve_v1,
                       gate_values_offset) == 32,
              "RNN training reserve offsets ABI");
static_assert(offsetof(nvk_cudnn_rnn_lstm_training_reserve_v1,
                       total_bytes) == 56,
              "RNN training reserve total size ABI");
static_assert(sizeof(nvk_cudnn_rnn_lstm_training_workspace_v1) == 56,
              "RNN training workspace layout size");
#else
_Static_assert(sizeof(nvk_cudnn_rnn_lstm_training_reserve_v1) == 64,
               "RNN training reserve header size");
_Static_assert(offsetof(nvk_cudnn_rnn_lstm_training_reserve_v1,
                        gate_values_offset) == 32,
               "RNN training reserve offsets ABI");
_Static_assert(offsetof(nvk_cudnn_rnn_lstm_training_reserve_v1,
                        total_bytes) == 56,
               "RNN training reserve total size ABI");
_Static_assert(sizeof(nvk_cudnn_rnn_lstm_training_workspace_v1) == 56,
               "RNN training workspace layout size");
#endif

#endif
