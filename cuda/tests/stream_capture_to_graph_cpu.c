#include "stream_capture_dependencies_internal.h"

#include <assert.h>
#include <stdint.h>

typedef struct {
    CUgraphNode handle;
    CUgraphNodeType type;
} FakeNode;

static bool lookup_type(void *context, CUgraphNode handle,
                        CUgraphNodeType *type_out)
{
    const FakeNode *nodes = context;
    for (size_t i = 0; i < 2; ++i) {
        if (nodes[i].handle == handle) {
            *type_out = nodes[i].type;
            return true;
        }
    }
    return false;
}

int main(void)
{
    const FakeNode graph_nodes[] = {
        {(CUgraphNode)(uintptr_t)0x100, CU_GRAPH_NODE_TYPE_KERNEL},
        {(CUgraphNode)(uintptr_t)0x200, CU_GRAPH_NODE_TYPE_MEMSET}
    };
    const CUgraphNode dependencies[] = {
        (CUgraphNode)(uintptr_t)0x100,
        (CUgraphNode)(uintptr_t)0x200
    };
    const CUgraphEdgeData edge_data[] = {
        {.from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
         .type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC},
        {0}
    };
    CUgraphNode *nodes = NULL;
    CUgraphEdgeData *data = NULL;

    assert(nvk_capture_graph_dependencies_build(
               lookup_type, (void *)graph_nodes, NULL, NULL, 0,
               &nodes, &data) == CUDA_SUCCESS);
    assert(nodes == NULL && data == NULL);

    assert(nvk_capture_graph_dependencies_build(
               lookup_type, (void *)graph_nodes, dependencies, edge_data, 2,
               &nodes, &data) == CUDA_SUCCESS);
    assert(nodes && data && nodes[0] == dependencies[0] &&
           nodes[1] == dependencies[1]);
    assert(same_edge_data(&data[0], &edge_data[0]) &&
           same_edge_data(&data[1], &edge_data[1]));
    free(nodes);
    free(data);

    CUgraphNode duplicate[] = {dependencies[0], dependencies[0]};
    nodes = (CUgraphNode *)(uintptr_t)1;
    data = (CUgraphEdgeData *)(uintptr_t)1;
    assert(nvk_capture_graph_dependencies_build(
               lookup_type, (void *)graph_nodes, duplicate, NULL, 2,
               &nodes, &data) == CUDA_ERROR_INVALID_VALUE);
    assert(nodes == NULL && data == NULL);

    CUgraphNode unknown[] = {(CUgraphNode)(uintptr_t)0x300};
    assert(nvk_capture_graph_dependencies_build(
               lookup_type, (void *)graph_nodes, unknown, NULL, 1,
               &nodes, &data) == CUDA_ERROR_INVALID_VALUE);
    assert(nodes == NULL && data == NULL);

    CUgraphEdgeData invalid = {
        .from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
        .type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    };
    assert(nvk_capture_graph_dependencies_build(
               lookup_type, (void *)graph_nodes, &dependencies[1], &invalid, 1,
               &nodes, &data) == CUDA_ERROR_INVALID_VALUE);
    assert(nodes == NULL && data == NULL);

    invalid = (CUgraphEdgeData){.reserved = {1}};
    assert(nvk_capture_graph_dependencies_build(
               lookup_type, (void *)graph_nodes, &dependencies[0], &invalid, 1,
               &nodes, &data) == CUDA_ERROR_INVALID_VALUE);
    assert(nodes == NULL && data == NULL);

    assert(nvk_capture_graph_dependencies_build(
               lookup_type, (void *)graph_nodes, dependencies, NULL,
               SIZE_MAX, &nodes, &data) == CUDA_ERROR_OUT_OF_MEMORY);
    assert(nodes == NULL && data == NULL);
    return 0;
}
