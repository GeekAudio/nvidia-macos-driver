/*
 * Compile this probe against the official NVIDIA cuDNN header and the local
 * header independently. It intentionally uses the vendor declaration instead
 * of restating the API prototype.
 */
#include <cudnn.h>

typedef cudnnStatus_t(CUDNNWINAPI *cudnn_folded_backward_data_fn)(
    const cudnnHandle_t, const cudnnFilterDescriptor_t,
    const cudnnTensorDescriptor_t, const cudnnConvolutionDescriptor_t,
    const cudnnTensorDescriptor_t, const cudnnTensorFormat_t,
    cudnnFilterDescriptor_t, cudnnTensorDescriptor_t,
    cudnnConvolutionDescriptor_t, cudnnTensorDescriptor_t,
    cudnnTensorTransformDescriptor_t, cudnnTensorTransformDescriptor_t,
    cudnnTensorTransformDescriptor_t, cudnnTensorTransformDescriptor_t);

static cudnn_folded_backward_data_fn const kFoldedBackwardData =
    &cudnnGetFoldedConvBackwardDataDescriptors;

int main(void) { return kFoldedBackwardData ? 0 : 1; }
