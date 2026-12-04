/* Compile once against this repository's subset declarations, then again
 * with -DNVK_CUDA_GRAPH_ABI_USE_OFFICIAL_HEADERS and the official CUDA 12.9.79
 * runtime and NVCC include directories. These assertions pin both public ABIs. */
#include <stddef.h>

#if defined(NVK_CUDA_GRAPH_ABI_USE_OFFICIAL_HEADERS)
#include <cuda.h>
#include <cuda_runtime_api.h>
#if CUDA_VERSION != 12090 || CUDART_VERSION != 12090
#error "This ABI fixture is pinned to official CUDA Toolkit 12.9.79 headers"
#endif
#else
#include "../cuda_subset.h"
#include "../include/cuda_runtime_api.h"
#endif

_Static_assert(CU_GRAPH_NODE_TYPE_GRAPH == 4, "Driver child graph node type");
_Static_assert(CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE == 0, "Driver clone ownership");
_Static_assert(CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE == 1, "Driver move ownership");
_Static_assert(sizeof(CUDA_CHILD_GRAPH_NODE_PARAMS) == 16, "Driver child params size");
_Static_assert(offsetof(CUDA_CHILD_GRAPH_NODE_PARAMS, graph) == 0, "Driver child graph offset");
_Static_assert(offsetof(CUDA_CHILD_GRAPH_NODE_PARAMS, ownership) == 8,
               "Driver child ownership offset");
_Static_assert(sizeof(CUDA_HOST_NODE_PARAMS) == 16, "Driver host params size");
_Static_assert(offsetof(CUDA_HOST_NODE_PARAMS, fn) == 0, "Driver host function offset");
_Static_assert(offsetof(CUDA_HOST_NODE_PARAMS, userData) == 8,
               "Driver host user data offset");
_Static_assert(sizeof(CUDA_HOST_NODE_PARAMS_v2) == 16, "Driver host v2 params size");
_Static_assert(offsetof(CUDA_HOST_NODE_PARAMS_v2, userData) == 8,
               "Driver host v2 user data offset");
_Static_assert(sizeof(CUgraphNodeParams) == 256, "Driver node params size");
_Static_assert(offsetof(CUgraphNodeParams, reserved0) == 4, "Driver reserved0 offset");
_Static_assert(offsetof(CUgraphNodeParams, host) == 16, "Driver host union offset");
_Static_assert(offsetof(CUgraphNodeParams, graph) == 16, "Driver union offset");
_Static_assert(offsetof(CUgraphNodeParams, reserved2) == 248, "Driver reserved2 offset");
_Static_assert(_Alignof(CUgraphNodeParams) == 8, "Driver node params alignment");

_Static_assert(cudaGraphNodeTypeGraph == 4, "Runtime child graph node type");
_Static_assert(cudaGraphChildGraphOwnershipClone == 0, "Runtime clone ownership");
_Static_assert(cudaGraphChildGraphOwnershipMove == 1, "Runtime move ownership");
_Static_assert(sizeof(struct cudaChildGraphNodeParams) == 16, "Runtime child params size");
_Static_assert(offsetof(struct cudaChildGraphNodeParams, graph) == 0,
               "Runtime child graph offset");
_Static_assert(offsetof(struct cudaChildGraphNodeParams, ownership) == 8,
               "Runtime child ownership offset");
_Static_assert(sizeof(struct cudaHostNodeParams) == 16, "Runtime host params size");
_Static_assert(offsetof(struct cudaHostNodeParams, fn) == 0,
               "Runtime host function offset");
_Static_assert(offsetof(struct cudaHostNodeParams, userData) == 8,
               "Runtime host user data offset");
_Static_assert(sizeof(struct cudaHostNodeParamsV2) == 16,
               "Runtime host v2 params size");
_Static_assert(offsetof(struct cudaHostNodeParamsV2, userData) == 8,
               "Runtime host v2 user data offset");
_Static_assert(sizeof(struct cudaGraphNodeParams) == 256, "Runtime node params size");
_Static_assert(offsetof(struct cudaGraphNodeParams, reserved0) == 4,
               "Runtime reserved0 offset");
_Static_assert(offsetof(struct cudaGraphNodeParams, host) == 16,
               "Runtime host union offset");
_Static_assert(offsetof(struct cudaGraphNodeParams, graph) == 16,
               "Runtime union offset");
_Static_assert(offsetof(struct cudaGraphNodeParams, reserved2) == 248,
               "Runtime reserved2 offset");
_Static_assert(_Alignof(struct cudaGraphNodeParams) == 8,
               "Runtime node params alignment");

void cuda_graph_node_set_params_abi_check(CUgraphNode driver_node,
                                           CUgraphNodeParams *driver_params,
                                           cudaGraphNode_t runtime_node,
                                           struct cudaGraphNodeParams *runtime_params)
{
    CUresult (*driver_add)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                           const CUDA_HOST_NODE_PARAMS *) = cuGraphAddHostNode;
    CUresult (*driver_get)(CUgraphNode, CUDA_HOST_NODE_PARAMS *) =
        cuGraphHostNodeGetParams;
    CUresult (*driver_set)(CUgraphNode, const CUDA_HOST_NODE_PARAMS *) =
        cuGraphHostNodeSetParams;
    CUresult (*driver_exec_set)(CUgraphExec, CUgraphNode,
                                const CUDA_HOST_NODE_PARAMS *) =
        cuGraphExecHostNodeSetParams;
    cudaError_t (*runtime_add)(cudaGraphNode_t *, cudaGraph_t,
                               const cudaGraphNode_t *, size_t,
                               const struct cudaHostNodeParams *) =
        cudaGraphAddHostNode;
    cudaError_t (*runtime_get)(cudaGraphNode_t, struct cudaHostNodeParams *) =
        cudaGraphHostNodeGetParams;
    cudaError_t (*runtime_set)(cudaGraphNode_t,
                               const struct cudaHostNodeParams *) =
        cudaGraphHostNodeSetParams;
    cudaError_t (*runtime_exec_set)(cudaGraphExec_t, cudaGraphNode_t,
                                    const struct cudaHostNodeParams *) =
        cudaGraphExecHostNodeSetParams;
    (void)driver_add;
    (void)driver_get;
    (void)driver_set;
    (void)driver_exec_set;
    (void)runtime_add;
    (void)runtime_get;
    (void)runtime_set;
    (void)runtime_exec_set;
    (void)cuGraphNodeSetParams(driver_node, driver_params);
    (void)cudaGraphNodeSetParams(runtime_node, runtime_params);
}
