#include "../kernels/cudnn/gnn_mha_gat_backward_f32_abi.h"

#include <stddef.h>

_Static_assert(sizeof(nvk_cudnn_gnn_mha_gat_backward_params) == 248,
               "GAT backward parameter ABI size");
_Static_assert(offsetof(nvk_cudnn_gnn_mha_gat_backward_params, n_src_nodes) ==
                   176,
               "GAT backward node-count ABI offset");
_Static_assert(offsetof(nvk_cudnn_gnn_mha_gat_backward_params,
                        activation_alpha) == 240,
               "GAT backward activation ABI offset");

int main(void) { return 0; }
