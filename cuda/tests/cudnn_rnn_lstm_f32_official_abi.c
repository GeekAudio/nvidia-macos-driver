#include <cudnn.h>

typedef cudnnStatus_t(CUDNNWINAPI *rnn_weight_space_signature)(
    cudnnHandle_t, cudnnRNNDescriptor_t, size_t *);
typedef cudnnStatus_t(CUDNNWINAPI *rnn_weight_params_signature)(
    cudnnHandle_t, cudnnRNNDescriptor_t, int32_t, size_t, const void *,
    int32_t, cudnnTensorDescriptor_t, void **, cudnnTensorDescriptor_t,
    void **);
typedef cudnnStatus_t(CUDNNWINAPI *rnn_workspace_signature)(
    cudnnHandle_t, cudnnRNNDescriptor_t, cudnnForwardMode_t,
    cudnnRNNDataDescriptor_t, size_t *, size_t *);
typedef cudnnStatus_t(CUDNNWINAPI *rnn_forward_signature)(
    cudnnHandle_t, cudnnRNNDescriptor_t, cudnnForwardMode_t, const int32_t *,
    cudnnRNNDataDescriptor_t, const void *, cudnnRNNDataDescriptor_t, void *,
    cudnnTensorDescriptor_t, const void *, void *, cudnnTensorDescriptor_t,
    const void *, void *, size_t, const void *, size_t, void *, size_t, void *);

#ifdef NVK_RNN_ABI_REQUIRE_OFFICIAL_VERSION
_Static_assert(CUDNN_VERSION == 92801, "cuDNN 9.28.1 headers expected");
#endif
_Static_assert(CUDNN_RNN_ALGO_STANDARD == 0 && CUDNN_LSTM == 2 &&
                   CUDNN_RNN_DOUBLE_BIAS == 2 && CUDNN_UNIDIRECTIONAL == 0 &&
                   CUDNN_LINEAR_INPUT == 0,
               "RNN configuration enum ABI");
_Static_assert(CUDNN_FWD_MODE_INFERENCE == 0 && CUDNN_FWD_MODE_TRAINING == 1,
               "RNN forward mode ABI");
_Static_assert(CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED == 0 &&
                   CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED == 1 &&
                   CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED == 2,
               "RNN data layout ABI");
_Static_assert(_Generic(&cudnnGetRNNWeightSpaceSize,
                        rnn_weight_space_signature: 1, default: 0),
               "cuDNN RNN weight-space signature");
_Static_assert(_Generic(&cudnnGetRNNWeightParams,
                        rnn_weight_params_signature: 1, default: 0),
               "cuDNN RNN weight-parameter signature");
_Static_assert(_Generic(&cudnnGetRNNTempSpaceSizes,
                        rnn_workspace_signature: 1, default: 0),
               "cuDNN RNN workspace signature");
_Static_assert(_Generic(&cudnnRNNForward,
                        rnn_forward_signature: 1, default: 0),
               "cuDNN RNN forward signature");
