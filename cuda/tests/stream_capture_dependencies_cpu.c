#include "stream_capture_dependencies_internal.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

static CUgraphNode token(uintptr_t value)
{
    return (CUgraphNode)value;
}

static void expect_frontier(CUgraphNode *nodes, CUgraphEdgeData *data,
                            size_t count, const CUgraphNode *expected_nodes,
                            const CUgraphEdgeData *expected_data,
                            size_t expected_count)
{
    assert(count == expected_count);
    for (size_t i = 0; i < count; ++i) {
        assert(nodes[i] == expected_nodes[i]);
        assert(same_edge_data(&data[i], &expected_data[i]));
    }
}

int main(void)
{
    const CUgraphNode a = token(1), b = token(2), c = token(3);
    const CUgraphEdgeData default_edge = {0};
    const CUgraphEdgeData programmatic = {
        .from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
        .type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    };
    CUgraphNode current_nodes[] = {a};
    CUgraphEdgeData current_data[] = {default_edge};
    CUgraphNode add_nodes[] = {b, c};
    CUgraphEdgeData add_data[] = {programmatic, default_edge};
    CUgraphNode *nodes = NULL;
    CUgraphEdgeData *data = NULL;
    size_t count = 0;

    assert(nvk_capture_dependencies_build(current_nodes, current_data, 1,
        add_nodes, add_data, 2, CU_STREAM_ADD_CAPTURE_DEPENDENCIES,
        &nodes, &data, &count) == CUDA_SUCCESS);
    const CUgraphNode merged_nodes[] = {a, b, c};
    const CUgraphEdgeData merged_data[] = {default_edge, programmatic, default_edge};
    expect_frontier(nodes, data, count, merged_nodes, merged_data, 3);
    free(nodes);
    free(data);

    /* ADD keeps existing edge metadata for a dependency already in the set. */
    CUgraphNode duplicate[] = {b};
    CUgraphEdgeData replacement[] = {default_edge};
    nodes = NULL;
    data = NULL;
    count = 0;
    assert(nvk_capture_dependencies_build(merged_nodes, merged_data, 3,
        duplicate, replacement, 1, CU_STREAM_ADD_CAPTURE_DEPENDENCIES,
        &nodes, &data, &count) == CUDA_SUCCESS);
    expect_frontier(nodes, data, count, merged_nodes, merged_data, 3);
    free(nodes);
    free(data);

    /* SET drops old dependencies and preserves parallel edge annotations. */
    CUgraphNode set_nodes[] = {c, a};
    CUgraphEdgeData set_data[] = {programmatic, default_edge};
    nodes = NULL;
    data = NULL;
    count = 0;
    assert(nvk_capture_dependencies_build(merged_nodes, merged_data, 3,
        set_nodes, set_data, 2, CU_STREAM_SET_CAPTURE_DEPENDENCIES,
        &nodes, &data, &count) == CUDA_SUCCESS);
    expect_frontier(nodes, data, count, set_nodes, set_data, 2);
    free(nodes);
    free(data);

    /* Empty SET clears the dependency frontier. */
    nodes = NULL;
    data = NULL;
    count = 0;
    assert(nvk_capture_dependencies_build(merged_nodes, merged_data, 3,
        NULL, NULL, 0, CU_STREAM_SET_CAPTURE_DEPENDENCIES,
        &nodes, &data, &count) == CUDA_SUCCESS);
    assert(nodes == NULL && data == NULL && count == 0);

    /* Invalid requests leave outputs empty and never mutate source arrays. */
    nodes = (CUgraphNode *)(uintptr_t)1;
    data = (CUgraphEdgeData *)(uintptr_t)1;
    count = 7;
    assert(nvk_capture_dependencies_build(current_nodes, current_data, 1,
        add_nodes, add_data, 2, 2, &nodes, &data, &count) == CUDA_ERROR_INVALID_VALUE);
    assert(nodes == NULL && data == NULL && count == 0);
    assert(current_nodes[0] == a && current_data[0].type == CU_GRAPH_DEPENDENCY_TYPE_DEFAULT);

    CUgraphNode conflict_nodes[] = {b, b};
    CUgraphEdgeData conflict_data[] = {programmatic, default_edge};
    assert(nvk_capture_dependencies_build(NULL, NULL, 0,
        conflict_nodes, conflict_data, 2, CU_STREAM_SET_CAPTURE_DEPENDENCIES,
        &nodes, &data, &count) == CUDA_ERROR_INVALID_VALUE);
    assert(nodes == NULL && data == NULL && count == 0);

    assert(nvk_capture_dependencies_build(NULL, NULL, 0,
        NULL, NULL, 1, CU_STREAM_ADD_CAPTURE_DEPENDENCIES,
        &nodes, &data, &count) == CUDA_ERROR_INVALID_VALUE);
    assert(nodes == NULL && data == NULL && count == 0);
    /* SET detaches removed frontier roots atomically and deduplicates them. */
    const CUgraphNode existing_roots[] = {token(9), b};
    const CUgraphNode old_frontier[] = {a, b};
    const CUgraphEdgeData old_data[] = {default_edge, default_edge};
    const CUgraphNode replacement_frontier[] = {a};
    CUgraphNode *detached = NULL;
    size_t detached_count = 0;
    assert(nvk_capture_detached_roots_build(existing_roots, 2,
        old_frontier, old_data, 2, replacement_frontier, 1,
        &detached, &detached_count) == CUDA_SUCCESS);
    const CUgraphNode expected_detached[] = {token(9), b};
    assert(detached_count == 2 && detached[0] == expected_detached[0] &&
           detached[1] == expected_detached[1]);
    free(detached);

    /* Empty SET detaches every prior dependency. */
    detached = NULL;
    detached_count = 0;
    assert(nvk_capture_detached_roots_build(NULL, 0, old_frontier, old_data, 2,
        NULL, 0, &detached, &detached_count) == CUDA_SUCCESS);
    assert(detached_count == 2 && detached[0] == a && detached[1] == b);
    free(detached);

    const CUgraphEdgeData mixed_data[] = {default_edge, programmatic};
    assert(nvk_capture_detached_roots_build(NULL, 0, old_frontier, mixed_data, 2,
        NULL, 0, &detached, &detached_count) == CUDA_SUCCESS);
    assert(detached_count == 1 && detached[0] == a);
    free(detached);

    detached = (CUgraphNode *)(uintptr_t)1;
    detached_count = 9;
    assert(nvk_capture_detached_roots_build(NULL, 0, old_frontier, old_data, 2,
        NULL, 1, &detached, &detached_count) == CUDA_ERROR_INVALID_VALUE);
    assert(detached == NULL && detached_count == 0);
    return 0;
}
