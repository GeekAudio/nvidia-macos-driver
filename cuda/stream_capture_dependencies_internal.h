#ifndef NVK_STREAM_CAPTURE_DEPENDENCIES_INTERNAL_H
#define NVK_STREAM_CAPTURE_DEPENDENCIES_INTERNAL_H

#include "cuda_subset.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Build a replacement dependency frontier without changing the caller's
 * current arrays. Callers commit the returned arrays only after validating
 * graph handles and their edge annotations. */
static inline bool same_edge_data(const CUgraphEdgeData *left,
                                  const CUgraphEdgeData *right)
{
    return memcmp(left, right, sizeof(*left)) == 0;
}

static inline bool nvk_capture_edge_data_valid_for_source(
    CUgraphNodeType source_type, const CUgraphEdgeData *data)
{
    if (!data)
        return true;
    for (size_t i = 0; i < sizeof(data->reserved); ++i)
        if (data->reserved[i])
            return false;
    if (data->to_port != CU_GRAPH_KERNEL_NODE_PORT_DEFAULT ||
        data->type > CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC)
        return false;
    if (data->type == CU_GRAPH_DEPENDENCY_TYPE_DEFAULT)
        return data->from_port == CU_GRAPH_KERNEL_NODE_PORT_DEFAULT;
    return source_type == CU_GRAPH_NODE_TYPE_KERNEL &&
           (data->from_port == CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC ||
            data->from_port == CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER);
}

typedef bool (*NVKCaptureNodeTypeLookup)(void *context, CUgraphNode node,
                                         CUgraphNodeType *type_out);

static inline CUresult nvk_capture_graph_dependencies_build(
    NVKCaptureNodeTypeLookup lookup, void *context,
    const CUgraphNode *incoming_nodes, const CUgraphEdgeData *incoming_data,
    size_t incoming_count, CUgraphNode **out_nodes,
    CUgraphEdgeData **out_data)
{
    if (!out_nodes || !out_data)
        return CUDA_ERROR_INVALID_VALUE;
    *out_nodes = NULL;
    *out_data = NULL;
    if (incoming_count && (!lookup || !incoming_nodes))
        return CUDA_ERROR_INVALID_VALUE;
    if (incoming_count > SIZE_MAX / sizeof(**out_nodes) ||
        incoming_count > SIZE_MAX / sizeof(**out_data))
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (!incoming_count)
        return CUDA_SUCCESS;

    CUgraphNode *nodes = malloc(incoming_count * sizeof(*nodes));
    CUgraphEdgeData *data = calloc(incoming_count, sizeof(*data));
    if (!nodes || !data) {
        free(nodes);
        free(data);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (size_t i = 0; i < incoming_count; ++i) {
        CUgraphNodeType source_type;
        if (!lookup(context, incoming_nodes[i], &source_type) ||
            !nvk_capture_edge_data_valid_for_source(
                source_type, incoming_data ? &incoming_data[i] : NULL)) {
            free(nodes);
            free(data);
            return CUDA_ERROR_INVALID_VALUE;
        }
        for (size_t j = 0; j < i; ++j)
            if (nodes[j] == incoming_nodes[i]) {
                free(nodes);
                free(data);
                return CUDA_ERROR_INVALID_VALUE;
            }
        nodes[i] = incoming_nodes[i];
        if (incoming_data)
            data[i] = incoming_data[i];
    }
    *out_nodes = nodes;
    *out_data = data;
    return CUDA_SUCCESS;
}

static inline CUresult nvk_capture_dependencies_build(
    const CUgraphNode *current_nodes, const CUgraphEdgeData *current_data,
    size_t current_count, const CUgraphNode *incoming_nodes,
    const CUgraphEdgeData *incoming_data, size_t incoming_count,
    unsigned int flags, CUgraphNode **out_nodes, CUgraphEdgeData **out_data,
    size_t *out_count)
{
    if (!out_nodes || !out_data || !out_count)
        return CUDA_ERROR_INVALID_VALUE;
    *out_nodes = NULL;
    *out_data = NULL;
    *out_count = 0;
    if (flags > CU_STREAM_SET_CAPTURE_DEPENDENCIES ||
        (current_count && (!current_nodes || !current_data)) ||
        (incoming_count && !incoming_nodes))
        return CUDA_ERROR_INVALID_VALUE;

    const bool replace = flags == CU_STREAM_SET_CAPTURE_DEPENDENCIES;
    const size_t prefix = replace ? 0 : current_count;
    if (incoming_count > SIZE_MAX - prefix)
        return CUDA_ERROR_OUT_OF_MEMORY;
    const size_t capacity = prefix + incoming_count;
    if (!capacity)
        return CUDA_SUCCESS;
    if (capacity > SIZE_MAX / sizeof(**out_nodes) ||
        capacity > SIZE_MAX / sizeof(**out_data))
        return CUDA_ERROR_OUT_OF_MEMORY;

    CUgraphNode *nodes = malloc(capacity * sizeof(*nodes));
    CUgraphEdgeData *data = malloc(capacity * sizeof(*data));
    if (!nodes || !data) {
        free(nodes);
        free(data);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (prefix) {
        for (size_t i = 0; i < prefix; ++i) {
            nodes[i] = current_nodes[i];
            data[i] = current_data[i];
        }
    }
    size_t count = prefix;
    for (size_t i = 0; i < incoming_count; ++i) {
        const CUgraphEdgeData zero = {0};
        const CUgraphEdgeData *candidate_data = incoming_data ? &incoming_data[i] : &zero;
        size_t existing = 0;
        while (existing < count && nodes[existing] != incoming_nodes[i])
            ++existing;
        if (existing < count) {
            /* ADD is set-like: an existing dependency remains unchanged. SET
             * rejects contradictory duplicate annotations in its input. */
            if (replace && !same_edge_data(&data[existing], candidate_data)) {
                free(nodes);
                free(data);
                return CUDA_ERROR_INVALID_VALUE;
            }
            continue;
        }
        nodes[count] = incoming_nodes[i];
        data[count] = *candidate_data;
        ++count;
    }

    *out_nodes = nodes;
    *out_data = data;
    *out_count = count;
    return CUDA_SUCCESS;
}

static inline CUresult nvk_capture_detached_roots_build(
    const CUgraphNode *existing_roots, size_t existing_count,
    const CUgraphNode *current_dependencies, const CUgraphEdgeData *current_data,
    size_t current_count,
    const CUgraphNode *replacement_dependencies, size_t replacement_count,
    CUgraphNode **out_roots, size_t *out_count)
{
    if (!out_roots || !out_count)
        return CUDA_ERROR_INVALID_VALUE;
    *out_roots = NULL;
    *out_count = 0;
    if ((existing_count && !existing_roots) ||
        (current_count && (!current_dependencies || !current_data)) ||
        (replacement_count && !replacement_dependencies))
        return CUDA_ERROR_INVALID_VALUE;
    if (current_count > SIZE_MAX - existing_count)
        return CUDA_ERROR_OUT_OF_MEMORY;
    const size_t capacity = existing_count + current_count;
    if (!capacity)
        return CUDA_SUCCESS;
    if (capacity > SIZE_MAX / sizeof(**out_roots))
        return CUDA_ERROR_OUT_OF_MEMORY;
    CUgraphNode *roots = malloc(capacity * sizeof(*roots));
    if (!roots)
        return CUDA_ERROR_OUT_OF_MEMORY;
    size_t count = existing_count;
    if (count)
        memcpy(roots, existing_roots, count * sizeof(*roots));
    for (size_t i = 0; i < current_count; ++i) {
        if (current_data[i].type != CU_GRAPH_DEPENDENCY_TYPE_DEFAULT)
            continue;
        size_t j = 0;
        while (j < replacement_count &&
               replacement_dependencies[j] != current_dependencies[i])
            ++j;
        if (j < replacement_count)
            continue;
        j = 0;
        while (j < count && roots[j] != current_dependencies[i])
            ++j;
        if (j == count)
            roots[count++] = current_dependencies[i];
    }
    *out_roots = roots;
    *out_count = count;
    return CUDA_SUCCESS;
}

#endif
