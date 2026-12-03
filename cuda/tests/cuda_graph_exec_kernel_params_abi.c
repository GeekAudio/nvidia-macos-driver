#include <stddef.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

typedef CUresult(*driver_exec_kernel_params_v2_signature)(
    CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v2 *);
typedef cudaError_t(CUDARTAPI *runtime_exec_kernel_params_signature)(
    cudaGraphExec_t, cudaGraphNode_t,
    const struct cudaKernelNodeParams *);

_Static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v1) == 56,
               "CUDA driver kernel-node v1 layout");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v1, kernelParams) == 40,
               "CUDA driver kernel-node v1 kernelParams offset");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v1, extra) == 48,
               "CUDA driver kernel-node v1 extra offset");
_Static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v2) == 72,
               "CUDA driver kernel-node v2 layout");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, kern) == 56,
               "CUDA driver kernel-node v2 kern offset");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, ctx) == 64,
               "CUDA driver kernel-node v2 context offset");
_Static_assert(sizeof(struct cudaKernelNodeParams) == 56,
               "CUDA runtime kernel-node layout");
_Static_assert(offsetof(struct cudaKernelNodeParams, kernelParams) == 40,
               "CUDA runtime kernelParams offset");
_Static_assert(offsetof(struct cudaKernelNodeParams, extra) == 48,
               "CUDA runtime extra offset");
_Static_assert(_Generic(&cuGraphExecKernelNodeSetParams,
                        driver_exec_kernel_params_v2_signature: 1,
                        default: 0),
               "CUDA 12 driver source alias uses v2 signature");
_Static_assert(_Generic(&cudaGraphExecKernelNodeSetParams,
                        runtime_exec_kernel_params_signature: 1,
                        default: 0),
               "CUDA runtime exec kernel-node setter signature");

int main(void)
{
    return 0;
}
