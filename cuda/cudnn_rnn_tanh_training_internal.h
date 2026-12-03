#ifndef NVK_CUDNN_RNN_TANH_TRAINING_INTERNAL_H
#define NVK_CUDNN_RNN_TANH_TRAINING_INTERNAL_H

#include "include/cudnn.h"

cudnnStatus_t nvk_cudnn_rnn_tanh_backward_data_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    const int32_t device_sequence_lengths[], cudnnRNNDataDescriptor_t y_desc,
    const void *y, const void *dy, cudnnRNNDataDescriptor_t x_desc, void *dx,
    cudnnTensorDescriptor_t h_desc, const void *hx, const void *dhy, void *dhx,
    cudnnTensorDescriptor_t c_desc, const void *cx, const void *dcy, void *dcx,
    size_t weight_space_size, const void *weight_space,
    size_t work_space_size, void *work_space, size_t reserve_space_size,
    void *reserve_space);

cudnnStatus_t nvk_cudnn_rnn_tanh_backward_weights_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    cudnnWgradMode_t add_grad, const int32_t device_sequence_lengths[],
    cudnnRNNDataDescriptor_t x_desc, const void *x,
    cudnnTensorDescriptor_t h_desc, const void *hx,
    cudnnRNNDataDescriptor_t y_desc, const void *y,
    size_t weight_space_size, void *dweight_space,
    size_t work_space_size, void *work_space, size_t reserve_space_size,
    void *reserve_space);

#endif
