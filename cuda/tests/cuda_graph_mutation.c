#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdbool.h>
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

_Static_assert(CU_GRAPH_NODE_TYPE_HOST == 3, "CUDA Driver host graph node ABI");
_Static_assert(CU_GRAPH_NODE_TYPE_GRAPH == 4, "CUDA Driver child graph node ABI");
_Static_assert(cudaGraphNodeTypeHost == 3, "CUDA Runtime host graph node ABI");
_Static_assert(cudaGraphNodeTypeGraph == 4, "CUDA Runtime child graph node ABI");

static void check_proc_addresses(void)
{
    const char *names[] = {
        "cuGraphDestroyNode",
        "cuGraphExecChildGraphNodeSetParams"
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        void *address = NULL;
        CUdriverProcAddressQueryResult found = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        DR(cuGetProcAddress(names[i], &address, 12090,
                            CU_GET_PROC_ADDRESS_DEFAULT, &found));
        ASSERT(address && found == CU_GET_PROC_ADDRESS_SUCCESS);
    }
}

static void test_node_removal_keeps_exec_snapshot(void)
{
    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    cudaGraphNode_t a = NULL, b = NULL, c = NULL, d = NULL;
    RT(cudaGraphCreate(&graph, 0));
    RT(cudaGraphAddEmptyNode(&a, graph, NULL, 0));
    RT(cudaGraphAddEmptyNode(&b, graph, &a, 1));
    RT(cudaGraphAddEmptyNode(&c, graph, &b, 1));
    RT(cudaGraphAddEmptyNode(&d, graph, &a, 1));
    RT(cudaGraphInstantiateWithFlags(&executable, graph, 0));

    RT(cudaGraphDestroyNode(b));
    cudaGraphNode_t nodes[3] = {NULL, NULL, NULL};
    size_t count = 3;
    RT(cudaGraphGetNodes(graph, nodes, &count));
    ASSERT(count == 3 && nodes[0] == a && nodes[1] == c && nodes[2] == d);
    cudaGraphNode_t from = NULL, to = NULL;
    count = 1;
    RT(cudaGraphGetEdges(graph, &from, &to, &count));
    ASSERT(count == 1 && from == a && to == d);

    /* The executable keeps its original nodes and edge snapshot. */
    RT(cudaGraphLaunch(executable, NULL));
    RT(cudaGraphDestroy(graph));
    RT(cudaGraphExecDestroy(executable));
}

static void test_memory_node_graph_rejects_removal(void)
{
    cudaGraph_t graph = NULL;
    cudaGraphNode_t ordinary = NULL, allocation = NULL;
    struct cudaMemAllocNodeParams params = {
        .poolProps = {
            .allocType = cudaMemAllocationTypePinned,
            .location = {cudaMemLocationTypeDevice, 0}
        },
        .bytesize = 256
    };
    RT(cudaGraphCreate(&graph, 0));
    RT(cudaGraphAddEmptyNode(&ordinary, graph, NULL, 0));
    RT(cudaGraphAddMemAllocNode(&allocation, graph, &ordinary, 1, &params));
    ASSERT(cudaGraphDestroyNode(ordinary) == cudaErrorInvalidValue);
    ASSERT(cudaGraphDestroyNode(allocation) == cudaErrorInvalidValue);
    RT(cudaGraphDestroy(graph));
}

static void test_child_node_owner_lifetime(void)
{
    cudaGraph_t leaf = NULL, parent = NULL, embedded = NULL;
    cudaGraphExec_t executable = NULL;
    cudaGraphNode_t leaf_node = NULL, child_node = NULL;
    cudaGraph_t removed_node_graph = NULL;
    size_t count = 0;
    RT(cudaGraphCreate(&leaf, 0));
    RT(cudaGraphAddEmptyNode(&leaf_node, leaf, NULL, 0));
    RT(cudaGraphCreate(&parent, 0));
    RT(cudaGraphAddChildGraphNode(&child_node, parent, NULL, 0, leaf));
    RT(cudaGraphChildGraphNodeGetGraph(child_node, &embedded));
    RT(cudaGraphInstantiateWithFlags(&executable, parent, 0));
    RT(cudaGraphDestroyNode(child_node));
    ASSERT(cudaGraphChildGraphNodeGetGraph(child_node, &removed_node_graph) ==
           cudaErrorInvalidValue);

    /* The executable's retained node owns its embedded graph until destroy. */
    RT(cudaGraphDestroy(parent));
    RT(cudaGraphDestroy(leaf));
    RT(cudaGraphGetNodes(embedded, NULL, &count));
    ASSERT(count == 1);
    RT(cudaGraphLaunch(executable, NULL));
    RT(cudaGraphExecDestroy(executable));
    ASSERT(cudaGraphGetNodes(embedded, NULL, &count) == cudaErrorInvalidValue);
}

static cudaGraph_t make_two_empty_nodes(bool add_edge)
{
    cudaGraph_t graph = NULL;
    cudaGraphNode_t first = NULL, second = NULL;
    RT(cudaGraphCreate(&graph, 0));
    RT(cudaGraphAddEmptyNode(&first, graph, NULL, 0));
    RT(cudaGraphAddEmptyNode(&second, graph,
                             add_edge ? &first : NULL, add_edge ? 1 : 0));
    return graph;
}

static void test_child_graph_exec_parameter_replacement(void)
{
    cudaGraph_t original_child = NULL, parent = NULL, replacement = NULL;
    cudaGraphExec_t executable = NULL;
    cudaGraphNode_t prefix = NULL, child_node = NULL;

    original_child = make_two_empty_nodes(true);
    RT(cudaGraphCreate(&parent, 0));
    RT(cudaGraphAddEmptyNode(&prefix, parent, NULL, 0));
    RT(cudaGraphAddChildGraphNode(&child_node, parent, &prefix, 1, original_child));
    RT(cudaGraphInstantiateWithFlags(&executable, parent, 0));
    /* Source graph compaction changes the node index, not the hNode token. */
    RT(cudaGraphDestroyNode(prefix));

    replacement = make_two_empty_nodes(true);
    RT(cudaGraphExecChildGraphNodeSetParams(executable, child_node, replacement));
    RT(cudaGraphDestroy(replacement));
    replacement = NULL;
    RT(cudaGraphLaunch(executable, NULL));

    replacement = make_two_empty_nodes(false);
    ASSERT(cudaGraphExecChildGraphNodeSetParams(executable, child_node, replacement) ==
           cudaErrorInvalidValue);
    RT(cudaGraphDestroy(replacement));
    replacement = NULL;

    RT(cudaGraphDestroyNode(child_node));
    replacement = make_two_empty_nodes(true);
    ASSERT(cudaGraphExecChildGraphNodeSetParams(executable, child_node, replacement) ==
           cudaErrorInvalidValue);
    RT(cudaGraphDestroy(replacement));
    RT(cudaGraphDestroy(original_child));
    RT(cudaGraphDestroy(parent));
    RT(cudaGraphExecDestroy(executable));
}

static cudaGraph_t capture_memset_copy_graph(cudaStream_t stream,
                                             void *device_pointer,
                                             void *host_pointer,
                                             unsigned char value)
{
    cudaGraph_t graph = NULL;
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemsetAsync(device_pointer, value, 1, stream));
    RT(cudaMemcpyAsync(host_pointer, device_pointer, 1,
                       cudaMemcpyDeviceToHost, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    return graph;
}

static void test_queued_child_replacement_numeric(void)
{
    cudaStream_t stream = NULL;
    cudaGraph_t original_child = NULL, parent = NULL, replacement = NULL;
    cudaGraphExec_t executable = NULL;
    cudaGraphNode_t prefix = NULL, child_node = NULL;
    unsigned char *device_value = NULL;
    unsigned char *host_before = NULL, *host_after = NULL;

    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    RT(cudaMalloc((void **)&device_value, 1));
    RT(cudaMallocHost((void **)&host_before, 1));
    RT(cudaMallocHost((void **)&host_after, 1));
    *host_before = 0;
    *host_after = 0;

    original_child = capture_memset_copy_graph(stream, device_value,
                                               host_before, 0x2a);
    replacement = capture_memset_copy_graph(stream, device_value,
                                             host_after, 0xd3);
    RT(cudaGraphCreate(&parent, 0));
    RT(cudaGraphAddEmptyNode(&prefix, parent, NULL, 0));
    RT(cudaGraphAddChildGraphNode(&child_node, parent, &prefix, 1,
                                  original_child));
    RT(cudaGraphInstantiateWithFlags(&executable, parent, 0));

    /* Queue the original child work, then compact the source node array. */
    RT(cudaGraphLaunch(executable, stream));
    RT(cudaGraphDestroyNode(prefix));
    RT(cudaGraphExecChildGraphNodeSetParams(executable, child_node, replacement));
    RT(cudaGraphDestroy(replacement));
    replacement = NULL;

    /* The second launch uses the replacement snapshot and a different pinned
     * destination. Both submitted launches must keep their own parameters. */
    RT(cudaGraphLaunch(executable, stream));
    RT(cudaGraphDestroy(parent));
    RT(cudaGraphDestroy(original_child));
    RT(cudaStreamSynchronize(stream));
    ASSERT(*host_before == 0x2a);
    ASSERT(*host_after == 0xd3);

    RT(cudaGraphExecDestroy(executable));
    RT(cudaFreeHost(host_after));
    RT(cudaFreeHost(host_before));
    RT(cudaFree(device_value));
    RT(cudaStreamDestroy(stream));
}

static void test_child_node_insertion_order_is_required(void)
{
    cudaGraph_t inner = NULL, original_child = NULL, parent = NULL;
    cudaGraph_t replacement = NULL;
    cudaGraphExec_t executable = NULL;
    cudaGraphNode_t inner_node = NULL, original_empty = NULL;
    cudaGraphNode_t original_graph = NULL, child_node = NULL;
    cudaGraphNode_t replacement_graph = NULL, replacement_empty = NULL;

    RT(cudaGraphCreate(&inner, 0));
    RT(cudaGraphAddEmptyNode(&inner_node, inner, NULL, 0));
    RT(cudaGraphCreate(&original_child, 0));
    RT(cudaGraphAddEmptyNode(&original_empty, original_child, NULL, 0));
    RT(cudaGraphAddChildGraphNode(&original_graph, original_child,
                                  &original_empty, 1, inner));
    RT(cudaGraphCreate(&parent, 0));
    RT(cudaGraphAddChildGraphNode(&child_node, parent, NULL, 0, original_child));
    RT(cudaGraphInstantiateWithFlags(&executable, parent, 0));

    RT(cudaGraphCreate(&replacement, 0));
    RT(cudaGraphAddChildGraphNode(&replacement_graph, replacement, NULL, 0, inner));
    RT(cudaGraphAddEmptyNode(&replacement_empty, replacement,
                             &replacement_graph, 1));
    ASSERT(cudaGraphExecChildGraphNodeSetParams(executable, child_node, replacement) ==
           cudaErrorInvalidValue);

    RT(cudaGraphDestroy(replacement));
    RT(cudaGraphDestroy(parent));
    RT(cudaGraphExecDestroy(executable));
    RT(cudaGraphDestroy(original_child));
    RT(cudaGraphDestroy(inner));
}

int main(void)
{
    check_proc_addresses();
    test_node_removal_keeps_exec_snapshot();
    test_memory_node_graph_rejects_removal();
    test_child_node_owner_lifetime();
    test_child_graph_exec_parameter_replacement();
    test_queued_child_replacement_numeric();
    test_child_node_insertion_order_is_required();
    puts("PASS CUDA Graph node mutation and child exec snapshots");
    return 0;
}
