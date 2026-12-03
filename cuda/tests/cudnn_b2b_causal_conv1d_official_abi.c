#include <cudnn.h>
#include <cudnn_subquadratic_ops.h>

typedef cudnnStatus_t(CUDNNWINAPI *b2b_forward_signature)(
    cudaStream_t, const void *, const void *, const void *, const void *,
    void *, void *, int, int, int, int, int, cudnnDataType_t);
typedef cudnnStatus_t(CUDNNWINAPI *b2b_backward_signature)(
    cudaStream_t, const void *, const void *, const void *, const void *,
    const void *, const void *, void *, void *, void *, void *, int, int, int,
    int, int, cudnnDataType_t, cudnnDataType_t);

#ifdef CUDNN_VERSION
_Static_assert(CUDNN_VERSION == 92801,
               "official cuDNN header version is 9.28.1");
#endif

_Static_assert(_Generic(&cudnnB2BCausalConv1dForward, b2b_forward_signature: 1,
                        default: 0),
               "official B2B causal-convolution forward signature");
_Static_assert(_Generic(&cudnnB2BCausalConv1dBackward, b2b_backward_signature: 1,
                        default: 0),
               "official B2B causal-convolution backward signature");

int main(void) { return 0; }
