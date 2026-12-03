#include <cudnn.h>
#ifdef NVK_RNN_ABI_INCLUDE_OFFICIAL_ADV
#include <cudnn_adv.h>
#endif

typedef cudnnStatus_t(CUDNNWINAPI *rnn_backward_data_v8_signature)(
    cudnnHandle_t, cudnnRNNDescriptor_t, const int32_t *,
    cudnnRNNDataDescriptor_t, const void *, const void *,
    cudnnRNNDataDescriptor_t, void *, cudnnTensorDescriptor_t, const void *,
    const void *, void *, cudnnTensorDescriptor_t, const void *, const void *,
    void *, size_t, const void *, size_t, void *, size_t, void *);
typedef cudnnStatus_t(CUDNNWINAPI *rnn_backward_weights_v8_signature)(
    cudnnHandle_t, cudnnRNNDescriptor_t, cudnnWgradMode_t, const int32_t *,
    cudnnRNNDataDescriptor_t, const void *, cudnnTensorDescriptor_t,
    const void *, cudnnRNNDataDescriptor_t, const void *, size_t, void *,
    size_t, void *, size_t, void *);

#ifdef NVK_RNN_ABI_REQUIRE_OFFICIAL_VERSION
_Static_assert(CUDNN_VERSION == 92801, "cuDNN 9.28.1 headers expected");
#endif
_Static_assert(CUDNN_WGRAD_MODE_ADD == 0 && CUDNN_WGRAD_MODE_SET == 1,
               "cuDNN WgradMode enum ABI");
_Static_assert(_Generic(&cudnnRNNBackwardData_v8,
                        rnn_backward_data_v8_signature: 1, default: 0),
               "cuDNN RNN backward-data v8 signature");
_Static_assert(_Generic(&cudnnRNNBackwardWeights_v8,
                        rnn_backward_weights_v8_signature: 1, default: 0),
               "cuDNN RNN backward-weights v8 signature");
