#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define ASSERT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        exit(1); \
    } \
} while (0)
#define RT(call) do { \
    cudaError_t result = (call); \
    if (result != cudaSuccess) { \
        fprintf(stderr, "line %d: %s returned %s (%d)\n", __LINE__, #call, \
                cudaGetErrorName(result), result); \
        exit(1); \
    } \
} while (0)
#define DR(call) ASSERT((call) == CUDA_SUCCESS)

_Static_assert(CU_GRAPH_NODE_TYPE_GRAPH == 4, "CUDA Driver child graph node ABI");
_Static_assert(cudaGraphNodeTypeGraph == 4, "CUDA Runtime child graph node ABI");

static void check_proc_addresses(void)
{
    const char *names[] = {
        "cuGraphAddChildGraphNode",
        "cuGraphChildGraphNodeGetGraph"
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        void *address = NULL;
        CUdriverProcAddressQueryResult found = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        DR(cuGetProcAddress(names[i], &address, 12090,
                            CU_GET_PROC_ADDRESS_DEFAULT, &found));
        ASSERT(address && found == CU_GET_PROC_ADDRESS_SUCCESS);
    }
}

static cudaGraph_t capture_add(CUfunction kernel, cudaStream_t stream,
                               CUdeviceptr a, CUdeviceptr b, CUdeviceptr out)
{
    uint32_t length = 1;
    void *arguments[] = {&a, &b, &out, &length};
    cudaGraph_t graph = NULL;
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    DR(cuLaunchKernel(kernel, 1, 1, 1, 64, 1, 1, 0, (CUstream)stream,
                      arguments, NULL));
    RT(cudaStreamEndCapture(stream, &graph));
    return graph;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: cuda_graph_child vector_add.cubin\n");
        return 2;
    }

    cudaGraph_t leaf = NULL, source = NULL, parent = NULL, clone = NULL;
    cudaGraph_t embedded_source = NULL, embedded_leaf = NULL;
    cudaGraph_t cloned_embedded_source = NULL, cloned_embedded_leaf = NULL;
    cudaGraphExec_t executable = NULL;
    cudaGraphNode_t leaf_node = NULL, source_child = NULL, parent_child = NULL;
    cudaGraphNode_t source_nodes[1] = {NULL}, parent_nodes[1] = {NULL};
    cudaGraphNode_t cloned_parent_nodes[1] = {NULL};
    cudaGraphNode_t nested_nodes[1] = {NULL}, cloned_nested_nodes[1] = {NULL};
    cudaGraphNode_t mapped = NULL;
    size_t count;
    const uint32_t left = 17, right = 29;
    uint32_t actual_leaf = 0, actual_dependent = 0;
    void *a = NULL, *b = NULL, *c = NULL, *d = NULL;
    cudaStream_t stream = NULL;
    CUmodule module = NULL;
    CUfunction kernel = NULL;

    RT(cudaMalloc(&a, sizeof(left)));
    RT(cudaMalloc(&b, sizeof(right)));
    RT(cudaMalloc(&c, sizeof(actual_leaf)));
    RT(cudaMalloc(&d, sizeof(actual_dependent)));
    RT(cudaMemcpy(a, &left, sizeof(left), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(b, &right, sizeof(right), cudaMemcpyHostToDevice));
    RT(cudaMemset(c, 0, sizeof(actual_leaf)));
    RT(cudaMemset(d, 0, sizeof(actual_dependent)));
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&kernel, module, "vector_add"));
    check_proc_addresses();
    leaf = capture_add(kernel, stream, (uintptr_t)a, (uintptr_t)b, (uintptr_t)c);
    count = 1;
    RT(cudaGraphGetNodes(leaf, &leaf_node, &count));
    ASSERT(count == 1 && leaf_node);
    RT(cudaGraphCreate(&source, 0));
    RT(cudaGraphAddChildGraphNode(&source_child, source, NULL, 0, leaf));
    cudaGraph_t source_embedded_leaf = NULL;
    cudaGraphNode_t source_leaf_node = NULL;
    RT(cudaGraphChildGraphNodeGetGraph(source_child, &source_embedded_leaf));
    count = 1;
    RT(cudaGraphGetNodes(source_embedded_leaf, &source_leaf_node, &count));
    ASSERT(count == 1 && source_leaf_node != leaf_node);
    RT(cudaGraphCreate(&parent, 0));
    DR(cuGraphAddChildGraphNode((CUgraphNode *)&parent_child, (CUgraph)parent,
                                NULL, 0, (CUgraph)source));
    CUgraphNodeType driver_type;
    enum cudaGraphNodeType runtime_type;
    DR(cuGraphNodeGetType((CUgraphNode)parent_child, &driver_type));
    RT(cudaGraphNodeGetType(parent_child, &runtime_type));
    ASSERT(driver_type == CU_GRAPH_NODE_TYPE_GRAPH &&
           runtime_type == cudaGraphNodeTypeGraph);
    DR(cuGraphChildGraphNodeGetGraph((CUgraphNode)parent_child,
                                     (CUgraph *)&embedded_source));
    ASSERT(embedded_source && embedded_source != source);

    /* The child graph is a deep snapshot. Both input handles can be destroyed. */
    RT(cudaGraphDestroy(source));
    source = NULL;
    RT(cudaGraphDestroy(leaf));
    leaf = NULL;

    count = 1;
    RT(cudaGraphGetNodes(embedded_source, source_nodes, &count));
    ASSERT(count == 1 && source_nodes[0] != source_child);
    RT(cudaGraphNodeFindInClone(&mapped, source_child, embedded_source));
    ASSERT(mapped == source_nodes[0]);
    RT(cudaGraphChildGraphNodeGetGraph(source_nodes[0], &embedded_leaf));
    count = 1;
    RT(cudaGraphGetNodes(embedded_leaf, nested_nodes, &count));
    ASSERT(count == 1 && nested_nodes[0] != source_leaf_node);
    ASSERT(cudaGraphNodeFindInClone(&mapped, leaf_node, embedded_leaf) ==
           cudaErrorInvalidValue);
    RT(cudaGraphNodeFindInClone(&mapped, source_leaf_node, embedded_leaf));
    ASSERT(mapped == nested_nodes[0]);

    /* Embedded graph handles are borrowed from their owning child node. */
    ASSERT(cudaGraphDestroy(embedded_source) == cudaErrorInvalidValue);
    ASSERT(cudaGraphDestroy(embedded_leaf) == cudaErrorInvalidValue);
    struct cudaMemAllocNodeParams allocation = {0};
    cudaGraphNode_t forbidden = NULL;
    ASSERT(cudaGraphAddMemAllocNode(&forbidden, embedded_leaf, NULL, 0,
                                   &allocation) == cudaErrorNotSupported);
    ASSERT(cudaGraphAddMemFreeNode(&forbidden, embedded_leaf, NULL, 0, NULL) ==
           cudaErrorNotSupported);

    RT(cudaGraphClone(&clone, parent));
    count = 1;
    RT(cudaGraphGetNodes(clone, cloned_parent_nodes, &count));
    ASSERT(count == 1 && cloned_parent_nodes[0] != parent_child);
    RT(cudaGraphNodeFindInClone(&mapped, parent_child, clone));
    ASSERT(mapped == cloned_parent_nodes[0]);
    RT(cudaGraphChildGraphNodeGetGraph(cloned_parent_nodes[0],
                                       &cloned_embedded_source));
    count = 1;
    RT(cudaGraphGetNodes(cloned_embedded_source, cloned_nested_nodes, &count));
    ASSERT(count == 1 && cloned_nested_nodes[0] != source_nodes[0]);
    RT(cudaGraphNodeFindInClone(&mapped, source_nodes[0], cloned_embedded_source));
    ASSERT(mapped == cloned_nested_nodes[0]);
    RT(cudaGraphChildGraphNodeGetGraph(cloned_nested_nodes[0],
                                       &cloned_embedded_leaf));
    count = 1;
    RT(cudaGraphGetNodes(cloned_embedded_leaf, parent_nodes, &count));
    ASSERT(count == 1 && parent_nodes[0] != nested_nodes[0]);
    RT(cudaGraphNodeFindInClone(&mapped, nested_nodes[0], cloned_embedded_leaf));
    ASSERT(mapped == parent_nodes[0]);

    cudaGraph_t dependent = capture_add(kernel, stream, (uintptr_t)c, (uintptr_t)a,
                                        (uintptr_t)d);
    cudaGraphNode_t dependent_node = NULL;
    RT(cudaGraphAddChildGraphNode(&dependent_node, parent, &parent_child, 1,
                                  dependent));
    RT(cudaGraphDestroy(dependent));

    /* Instantiation owns a recursive snapshot. Mutations through get-graph
     * affect the graph node but do not rewrite an existing executable. */
    RT(cudaGraphInstantiateWithFlags(&executable, parent, 0));
    cudaGraphNode_t added_after_instantiate = NULL;
    RT(cudaGraphAddEmptyNode(&added_after_instantiate, embedded_leaf,
                             nested_nodes, 1));
    count = 2;
    RT(cudaGraphGetNodes(embedded_leaf, NULL, &count));
    ASSERT(count == 2);

    /* Graph and source lifetimes are independent from the executable snapshot. */
    RT(cudaGraphDestroy(clone));
    clone = NULL;
    RT(cudaGraphDestroy(parent));
    parent = NULL;
    RT(cudaGraphLaunch(executable, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(&actual_leaf, c, sizeof(actual_leaf), cudaMemcpyDeviceToHost));
    RT(cudaMemcpy(&actual_dependent, d, sizeof(actual_dependent),
                  cudaMemcpyDeviceToHost));
    ASSERT(actual_leaf == left + right && actual_dependent == 2 * left + right);
    RT(cudaGraphExecDestroy(executable));
    executable = NULL;
    count = 0;
    ASSERT(cudaGraphGetNodes(embedded_source, NULL, &count) == cudaErrorInvalidValue);
    DR(cuModuleUnload(module));
    RT(cudaStreamDestroy(stream));
    RT(cudaFree(a));
    RT(cudaFree(b));
    RT(cudaFree(c));
    RT(cudaFree(d));

    puts("PASS CUDA child graph ABI, nested GPU dependencies, clone and exec lifetime");
    return 0;
}
