#if defined(NVK_TEST_DRIVER_V1)
#define CUDA_API_PER_THREAD_DEFAULT_STREAM
#endif

#include <cuda.h>

#include <stddef.h>

#if defined(NVK_TEST_DRIVER_V1)
_Static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v1) == 56,
               "CUDA 12.9 v1 kernel graph params ABI size");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v1, extra) == 48,
               "CUDA 12.9 v1 packed extra ABI offset");

void nvk_test_graph_kernel_node_params_v1(CUgraphNode node)
{
    CUDA_KERNEL_NODE_PARAMS_v1 params = {0};
    (void)cuGraphKernelNodeGetParams(node, &params);
    (void)cuGraphKernelNodeSetParams(node, &params);
}
#else
_Static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v2) == 72,
               "CUDA 12.9 v2 kernel graph params ABI size");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, kern) == 56,
               "CUDA 12.9 v2 CUkernel ABI offset");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, ctx) == 64,
               "CUDA 12.9 v2 context ABI offset");

void nvk_test_graph_kernel_node_params_v2(CUgraphNode node)
{
    CUDA_KERNEL_NODE_PARAMS params = {0};
    (void)cuGraphKernelNodeGetParams(node, &params);
    (void)cuGraphKernelNodeSetParams(node, &params);
}
#endif
