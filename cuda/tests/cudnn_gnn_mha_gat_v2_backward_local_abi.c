#include "../kernels/cudnn/gnn_mha_gat_v2_backward_f32_abi.h"
#include "../include/cudnn_gnn_mha_gat_v2_backward.h"

#include <stddef.h>

_Static_assert(sizeof(nvk_cudnn_gnn_mha_gat_v2_backward_params) == 248,
               "GATv2 backward parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_backward_params,
                        n_src_nodes) == 184,
               "GATv2 backward node-count ABI offset");
_Static_assert(offsetof(nvk_cudnn_gnn_mha_gat_v2_backward_params,
                        activation_alpha) == 244,
               "GATv2 backward activation ABI offset");

typedef cudnnStatus_t(CUDNNWINAPI *local_gat_v2_backward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, const void *, const void *, const void *, const void *,
    const float *, const float *, void *, void *, void *, void *, void *, void *,
    void *, int, const cudnnGnnMhaParams_t *, cudnnDataType_t,
    cudnnDataType_t);
_Static_assert(__builtin_types_compatible_p(
                   __typeof__(&cudnnGnnMhaGatV2Backward),
                   local_gat_v2_backward_signature),
               "local GATv2 backward declaration ABI");

int main(void) { return 0; }
