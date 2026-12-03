#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>

typedef cudnnStatus_t(CUDNNWINAPI *b2b_forward_signature)(
    cudaStream_t, const void *, const void *, const void *, const void *,
    void *, void *, int, int, int, int, int, cudnnDataType_t);

#ifdef CUDNN_VERSION
_Static_assert(CUDNN_VERSION == 92801,
               "official cuDNN header version is 9.28.1");
#endif

_Static_assert(_Generic(&cudnnB2BCausalConv1dForward, b2b_forward_signature: 1,
                        default: 0),
               "official B2B causal-convolution forward signature");

int main(void) { return 0; }
