#include <cuda_runtime_api.h>

typedef cudaError_t (CUDARTAPI *RuntimeGraphKernelGetParamsFn)(
    cudaGraphNode_t, struct cudaKernelNodeParams *);
typedef cudaError_t (CUDARTAPI *RuntimeGraphKernelSetParamsFn)(
    cudaGraphNode_t, const struct cudaKernelNodeParams *);

_Static_assert(_Generic(&cudaGraphKernelNodeGetParams,
                        RuntimeGraphKernelGetParamsFn: 1, default: 0),
               "Runtime graph kernel getter matches the CUDA 12.9 ABI");
_Static_assert(_Generic(&cudaGraphKernelNodeSetParams,
                        RuntimeGraphKernelSetParamsFn: 1, default: 0),
               "Runtime graph kernel setter matches the CUDA 12.9 ABI");

int nvk_test_runtime_graph_kernel_node_params_official_abi(void)
{
    return 0;
}
