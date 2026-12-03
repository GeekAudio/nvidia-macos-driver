#include <cudnn.h>

typedef cudnnStatus_t(CUDNNWINAPI *rnn_build_dynamic_signature)(
    cudnnHandle_t, cudnnRNNDescriptor_t, int32_t);

#ifdef NVK_RNN_ABI_REQUIRE_OFFICIAL_VERSION
_Static_assert(CUDNN_VERSION == 92801, "cuDNN 9.28.1 headers expected");
#endif
_Static_assert(CUDNN_RNN_ALGO_PERSIST_DYNAMIC == 2,
               "cuDNN persistent-dynamic algorithm ABI");
_Static_assert(_Generic(&cudnnBuildRNNDynamic,
                        rnn_build_dynamic_signature: 1, default: 0),
               "cuDNN 9.28.1 cudnnBuildRNNDynamic signature");
