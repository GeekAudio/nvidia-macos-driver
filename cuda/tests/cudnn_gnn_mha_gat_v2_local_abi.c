#include "../include/cudnn_gnn_mha_gat_v2.h"
#include "../kernels/cudnn/gnn_mha_gat_v2_f32_abi.h"

#include <stddef.h>

typedef cudnnStatus_t(CUDNNWINAPI *local_gat_v2_forward_signature)(
    cudaStream_t, const cudnnGnnCscGraph_t *, const void *, const void *,
    const void *, const void *, const float *, void *, void *, void *, int,
    const cudnnGnnMhaParams_t *, cudnnDataType_t);

_Static_assert(sizeof(cudnnGnnMhaParams_t) == 16,
               "cuDNN 9.28.1 GATv2 parameter struct ABI");
_Static_assert(_Generic(&cudnnGnnMhaGatV2Forward,
                        local_gat_v2_forward_signature: 1, default: 0),
               "local cuDNN GATv2 forward declaration ABI");
_Static_assert(sizeof(nvk_cudnn_gnn_mha_gat_v2_params) == 144,
               "GATv2 kernel launch parameter ABI");

int main(void) { return 0; }
