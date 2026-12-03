#include <cudnn.h>

typedef cudnnStatus_t(CUDNNWINAPI *reorder_filter_bias_signature)(
    cudnnHandle_t, const cudnnFilterDescriptor_t, cudnnReorderType_t,
    const void *, void *, int, const void *, void *);

_Static_assert(_Generic(&cudnnReorderFilterAndBias,
                        reorder_filter_bias_signature: 1, default: 0),
               "cuDNN cudnnReorderFilterAndBias ABI signature");
_Static_assert(CUDNN_DATA_INT8x32 == 8 && CUDNN_TENSOR_NCHW_VECT_C == 2,
               "cuDNN INT8x32 vectorized-filter enum values");
_Static_assert(CUDNN_DEFAULT_REORDER == 0 && CUDNN_NO_REORDER == 1,
               "cuDNN reorder mode enum values");

int main(void) { return 0; }
