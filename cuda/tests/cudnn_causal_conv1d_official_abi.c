#include <cudnn_subquadratic_ops.h>

typedef cudnnStatus_t(CUDNNWINAPI *subquadratic_version_signature)(void);
typedef cudnnStatus_t(CUDNNWINAPI *causal_forward_signature)(
    cudaStream_t, const void *, const void *, const void *, void *, int, int,
    int, int, cudnnDataType_t, cudnnCausalConv1dActivation_t);
typedef cudnnStatus_t(CUDNNWINAPI *causal_backward_signature)(
    cudaStream_t, const void *, const void *, const void *, const void *, void *,
    void *, void *, int, int, int, int, cudnnDataType_t, cudnnDataType_t,
    cudnnCausalConv1dActivation_t);
typedef cudnnStatus_t(CUDNNWINAPI *causal_nwh_forward_signature)(
    cudaStream_t, const void *, const void *, const void *, void *, int, int,
    int, int, cudnnDataType_t, cudnnCausalConv1dActivation_t);
typedef cudnnStatus_t(CUDNNWINAPI *causal_nwh_backward_signature)(
    cudaStream_t, const void *, const void *, const void *, const void *, void *,
    void *, void *, int, int, int, int, cudnnDataType_t, cudnnDataType_t,
    cudnnCausalConv1dActivation_t);

#ifdef CUDNN_VERSION
_Static_assert(CUDNN_VERSION == 92801,
               "official cuDNN header version is 9.28.1");
#endif

_Static_assert(_Generic(&cudnnSubquadraticOpsVersionCheck,
                        subquadratic_version_signature: 1, default: 0),
               "subquadratic version check signature");
_Static_assert(_Generic(&cudnnCausalConv1dForward,
                        causal_forward_signature: 1, default: 0),
               "causal convolution forward signature");
_Static_assert(_Generic(&cudnnCausalConv1dBackward,
                        causal_backward_signature: 1, default: 0),
               "causal convolution backward signature");
_Static_assert(_Generic(&cudnnCausalConv1dNwhForward,
                        causal_nwh_forward_signature: 1, default: 0),
               "NWH causal convolution forward signature");
_Static_assert(_Generic(&cudnnCausalConv1dNwhBackward,
                        causal_nwh_backward_signature: 1, default: 0),
               "NWH causal convolution backward signature");
_Static_assert(CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY == 0,
               "identity activation enum value");
_Static_assert(CUDNN_CAUSAL_CONV1D_ACTIVATION_SILU == 1,
               "SiLU activation enum value");

int main(void) { return 0; }
