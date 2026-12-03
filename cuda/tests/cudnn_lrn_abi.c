#include <cudnn.h>

typedef cudnnStatus_t(CUDNNWINAPI *lrn_create_signature)(cudnnLRNDescriptor_t *);
typedef cudnnStatus_t(CUDNNWINAPI *lrn_set_signature)(
    cudnnLRNDescriptor_t, unsigned, double, double, double);
typedef cudnnStatus_t(CUDNNWINAPI *lrn_get_signature)(
    cudnnLRNDescriptor_t, unsigned *, double *, double *, double *);
typedef cudnnStatus_t(CUDNNWINAPI *lrn_destroy_signature)(cudnnLRNDescriptor_t);
typedef cudnnStatus_t(CUDNNWINAPI *lrn_forward_signature)(
    cudnnHandle_t, cudnnLRNDescriptor_t, cudnnLRNMode_t, const void *,
    const cudnnTensorDescriptor_t, const void *, const void *,
    const cudnnTensorDescriptor_t, void *);
typedef cudnnStatus_t(CUDNNWINAPI *lrn_backward_signature)(
    cudnnHandle_t, cudnnLRNDescriptor_t, cudnnLRNMode_t, const void *,
    const cudnnTensorDescriptor_t, const void *,
    const cudnnTensorDescriptor_t, const void *,
    const cudnnTensorDescriptor_t, const void *, const void *,
    const cudnnTensorDescriptor_t, void *);

#define CHECK_SIGNATURE(symbol, signature)                                      \
  _Static_assert(_Generic(&(symbol), signature: 1, default: 0),                 \
                 #symbol " has the cuDNN 9.28.1 function type")

CHECK_SIGNATURE(cudnnCreateLRNDescriptor, lrn_create_signature);
CHECK_SIGNATURE(cudnnSetLRNDescriptor, lrn_set_signature);
CHECK_SIGNATURE(cudnnGetLRNDescriptor, lrn_get_signature);
CHECK_SIGNATURE(cudnnDestroyLRNDescriptor, lrn_destroy_signature);
CHECK_SIGNATURE(cudnnLRNCrossChannelForward, lrn_forward_signature);
CHECK_SIGNATURE(cudnnLRNCrossChannelBackward, lrn_backward_signature);
