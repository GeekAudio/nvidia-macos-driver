#include "cuda_graph_internal.h"
#include "cuda_launch_params_internal.h"
#include "driver_state_lock.h"
#include "cuda_user_object.h"
#include "stream_capture_dependencies_internal.h"

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    CUgraphNode *nodes;
    size_t count, capacity;
} Frontier;

typedef struct GraphNode {
    CUgraphNode handle;
    CUgraphNode cloned_from;
    CUgraphNodeType type;
    size_t references;
    union {
        CudaGraphKernel kernel;
        CudaGraphMemory memory;
        CUDA_HOST_NODE_PARAMS host;
        CUevent event;
        struct {
            CUDA_MEM_ALLOC_NODE_PARAMS params;
            CUmemAccessDesc access;
        } allocation;
        CUdeviceptr free_address;
    } command;
    CudaGraphAllocation *allocation;
    void **arguments;
    size_t *argument_sizes;
    size_t argument_bytes;
    bool arguments_from_extra;
    void *packed_arguments;
    size_t packed_arguments_size;
    void *packed_extra[5];
    void *retained_owner;
    CudaGraphOwnerRetainFn retain_owner;
    CudaGraphOwnerReleaseFn release_owner;
    CUgraph child_graph; /* Owned by this node; GetGraph returns a borrowed handle. */
} GraphNode;

typedef struct {
    size_t from, to;
    CUgraphEdgeData data;
} GraphEdge;

struct CudaCaptureStream {
    CUstream stream;
    const void *thread;
    bool blocks_legacy;
    CUgraph graph;
    Frontier pending;
    CUgraphEdgeData *edge_data;
    size_t edge_capacity;
    CudaCaptureStream *next;
};

typedef struct CapturedEvent {
    CUevent event;
    Frontier pending;
    CUgraphEdgeData *edge_data;
    struct CapturedEvent *next;
} CapturedEvent;

struct CUgraph_st {
    CUgraph handle;
    CUcontext context;
    GraphNode **nodes;
    size_t count, capacity;
    GraphEdge *edges;
    size_t edge_count, edge_capacity;
    CudaCaptureStream *streams;
    CudaCaptureStream *origin;
    CUstreamCaptureMode mode;
    bool invalidated;
    bool memory_nodes;
    bool capture_to_existing_graph;
    size_t capture_start_node_count;
    bool embedded; /* Lifetime belongs to the owning child graph node. */
    unsigned depth;
    const void *owner_key;
    CapturedEvent *events;
    CUgraphNode *capture_detached_roots;
    size_t capture_detached_count;
    CudaGraphUserObjectRef *user_objects;
    size_t user_object_count, user_object_capacity;
    CUgraph next;
};

struct CUgraphExec_st {
    CUgraphExec handle;
    CUcontext context;
    GraphNode **nodes;
    CUgraphNode *source_nodes;
    bool *source_node_present;
    bool *node_enabled;
    size_t count;
    GraphEdge *edges;
    size_t edge_count;
    size_t *order;
    CUgraphExec *children; /* Recursive, immutable snapshots for child nodes. */
    CUgraphExec *retired_children; /* Keep prior snapshots alive for queued work. */
    size_t retired_child_count, retired_child_capacity;
    CudaGraphUserObjectRef *user_objects;
    size_t user_object_count, user_object_capacity;
    CUgraph source_graph;
    bool memory_nodes;
    bool auto_free;
    bool registered;
    CUgraphExec next;
};

typedef struct DeferredUserObjectLease {
    CUcontext context;
    uint64_t serial;
    CudaGraphUserObjectRef *user_objects;
    size_t user_object_count, user_object_capacity;
    struct DeferredUserObjectLease *next;
} DeferredUserObjectLease;

static CUgraph graphs;
static CUgraphExec executables;
static size_t active_captures;
static _Thread_local CUstreamCaptureMode thread_mode;
static _Thread_local const void *capture_thread;
static _Thread_local CudaGraphReplayPhase replay_phase;
static _Thread_local NvkCudaGraphRuntimeFunctionToken runtime_function_token;
static DeferredUserObjectLease *deferred_user_object_leases;

/* Nested graph traversal is recursive. Bound it before allocating or walking
 * untrusted graph trees so a malformed host-side graph cannot exhaust stack. */
#define CUDA_GRAPH_MAX_NESTING 128u

static void delete_graph(CUgraph graph);
static void delete_exec_object(CUgraphExec exec);
static CUresult clone_graph_object(CUgraph original, bool embedded,
                                   unsigned depth, CUgraph *out);
static CUresult clone_graph_node(const GraphNode *source, unsigned depth,
                                 GraphNode **out);
static CUresult get_graph_node(CUgraphNode handle, GraphNode **out);
static CUresult locate_graph_node(CUgraphNode handle, CUgraph *graph_out,
                                  size_t *index_out, GraphNode **node_out);
static CUresult retain_cloned_node_owner(const GraphNode *source, GraphNode *clone);
static GraphNode **find_node_slot(CUcontext context, CUgraphNode handle);
static CUresult collect_exec_user_objects(CUgraphExec exec,
                                          CudaGraphUserObjectRef **refs,
                                          size_t *count, size_t *capacity,
                                          unsigned depth);
static void release_exec_user_objects(CUgraphExec exec, unsigned depth);
static void append_user_object_lease(DeferredUserObjectLease *lease);
static CUresult copy_kernel_arguments(CUfunction function,
                                      uint32_t parameter_count,
                                      void **kernel_params,
                                      void **extra,
                                      void ***arguments_out,
                                      size_t **argument_sizes_out,
                                      size_t *argument_bytes_out,
                                      void **packed_arguments_out,
                                      size_t *packed_arguments_size_out);
static CUresult pack_kernel_arguments(CUfunction function,
                                      uint32_t parameter_count,
                                      const size_t *argument_sizes,
                                      void **arguments,
                                      void **packed_arguments_out,
                                      size_t *packed_arguments_size_out);
static void set_node_extra_options(GraphNode *node);

static void *grow_array(void *current, size_t *capacity, size_t length, size_t width)
{
    if (length <= *capacity)
        return current;
    size_t limit = SIZE_MAX / width;
    if (length > limit)
        return NULL;
    size_t next = *capacity <= limit / 2 ? *capacity * 2 : limit;
    if (next < 8 && limit >= 8)
        next = 8;
    if (next < length)
        next = length;
    void *buffer = realloc(current, next * width);
    if (buffer)
        *capacity = next;
    return buffer;
}

static CUresult graph_topological_order(size_t node_count, const GraphEdge *edges,
                                        size_t edge_count, size_t **out_order)
{
    if (!out_order || (edge_count && !edges))
        return CUDA_ERROR_INVALID_VALUE;
    *out_order = NULL;
    if (!node_count)
        return edge_count ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
    if (node_count > SIZE_MAX / sizeof(size_t) ||
        edge_count > SIZE_MAX / sizeof(size_t))
        return CUDA_ERROR_OUT_OF_MEMORY;

    size_t *indegree = calloc(node_count, sizeof(*indegree));
    size_t *first = malloc(node_count * sizeof(*first));
    size_t *next = edge_count ? malloc(edge_count * sizeof(*next)) : NULL;
    size_t *order = malloc(node_count * sizeof(*order));
    if (!indegree || !first || (edge_count && !next) || !order) {
        free(indegree);
        free(first);
        free(next);
        free(order);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (size_t i = 0; i < node_count; ++i)
        first[i] = SIZE_MAX;
    for (size_t i = 0; i < edge_count; ++i) {
        if (edges[i].from >= node_count || edges[i].to >= node_count ||
            indegree[edges[i].to] == SIZE_MAX) {
            free(indegree);
            free(first);
            free(next);
            free(order);
            return CUDA_ERROR_INVALID_VALUE;
        }
        ++indegree[edges[i].to];
        next[i] = first[edges[i].from];
        first[edges[i].from] = i;
    }

    size_t head = 0, tail = 0;
    for (size_t i = 0; i < node_count; ++i)
        if (!indegree[i])
            order[tail++] = i;
    while (head < tail) {
        const size_t node = order[head++];
        for (size_t edge = first[node]; edge != SIZE_MAX; edge = next[edge]) {
            const size_t dependent = edges[edge].to;
            if (--indegree[dependent] == 0)
                order[tail++] = dependent;
        }
    }
    free(indegree);
    free(first);
    free(next);
    if (tail != node_count) {
        free(order);
        return CUDA_ERROR_INVALID_VALUE;
    }
    *out_order = order;
    return CUDA_SUCCESS;
}

static bool has_annotated_edges(const GraphEdge *edges, size_t count)
{
    const CUgraphEdgeData zero = {0};
    for (size_t i = 0; i < count; ++i)
        if (!same_edge_data(&edges[i].data, &zero))
            return true;
    return false;
}

static size_t find_edge(const GraphEdge *edges, size_t count, size_t from, size_t to,
                        const CUgraphEdgeData *data)
{
    for (size_t i = 0; i < count; ++i)
        if (edges[i].from == from && edges[i].to == to &&
            (!data || same_edge_data(&edges[i].data, data)))
            return i;
    return SIZE_MAX;
}

static bool valid_edge_data_between(const GraphNode *from, const GraphNode *to,
                                    const CUgraphEdgeData *data)
{
    if (!data)
        return true;
    if (!from || !nvk_capture_edge_data_valid_for_source(from->type, data))
        return false;
    return data->type == CU_GRAPH_DEPENDENCY_TYPE_DEFAULT ||
           !to || to->type == CU_GRAPH_NODE_TYPE_KERNEL;
}

static bool valid_edge_data(CUgraph graph, size_t from, size_t to,
                            const CUgraphEdgeData *data)
{
    return valid_edge_data_between(graph->nodes[from], graph->nodes[to], data);
}

static CUresult graph_context(CUcontext *context)
{
    CUresult result = cuCtxGetCurrent(context);
    if (result == CUDA_SUCCESS && *context)
        nvk_graph_reap_completed_user_objects(*context);
    if (result != CUDA_SUCCESS)
        return result;
    return *context ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

static CUresult stream_context(CUstream stream, CUcontext *context, unsigned int *flags)
{
    CUresult result = graph_context(context);
    if (result != CUDA_SUCCESS)
        return result;
    return cuStreamGetFlags(stream, flags);
}

static CUgraph find_graph(CUcontext context, CUgraph handle)
{
    for (CUgraph g = graphs; g; g = g->next)
        if (g->context == context && g->handle == handle)
            return g;
    return NULL;
}

static CUgraphExec find_exec(CUcontext context, CUgraphExec handle)
{
    for (CUgraphExec exec = executables; exec; exec = exec->next)
        if (exec->context == context && exec->handle == handle)
            return exec;
    return NULL;
}

static bool legacy(CUstream stream)
{
    return !stream || stream == CU_STREAM_LEGACY;
}

static CUresult find_capture(CUcontext context, CUstream stream, CudaCaptureStream **found)
{
    *found = NULL;
    if (!active_captures)
        return CUDA_SUCCESS;
    for (CUgraph g = graphs; g; g = g->next) {
        if (g->context != context)
            continue;
        for (CudaCaptureStream *s = g->streams; s; s = s->next) {
            if (s->stream == stream &&
                (stream != CU_STREAM_PER_THREAD || s->thread == capture_thread)) {
                *found = s;
                return CUDA_SUCCESS;
            }
            if (legacy(stream) && s->blocks_legacy)
                return CUDA_ERROR_STREAM_CAPTURE_IMPLICIT;
        }
    }
    return CUDA_SUCCESS;
}

CUresult nvk_graph_capture_target(CUcontext context, CUstream stream,
                                  CudaCaptureStream **target)
{
    NVK_CUDA_DRIVER_GUARD();
    CUresult result = find_capture(context, stream, target);
    if (result == CUDA_SUCCESS && *target && (*target)->graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    return result;
}

CUresult nvk_graph_unsupported(CudaCaptureStream *target)
{
    NVK_CUDA_DRIVER_GUARD();
    target->graph->invalidated = true;
    return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
}

CUresult nvk_graph_check_stream(CUcontext context, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    CudaCaptureStream *target;
    CUresult result = nvk_graph_capture_target(context, stream, &target);
    if (result == CUDA_SUCCESS && target)
        result = nvk_graph_unsupported(target);
    return result;
}

CUresult nvk_graph_check_context(CUcontext context, bool includes_all_streams)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!active_captures)
        return CUDA_SUCCESS;
    bool rejected = false;
    for (CUgraph g = graphs; g; g = g->next) {
        if (g->context != context || !g->streams)
            continue;
        bool local = g->origin->thread == capture_thread;
        bool unsafe = (thread_mode != CU_STREAM_CAPTURE_MODE_RELAXED &&
                       local && g->mode != CU_STREAM_CAPTURE_MODE_RELAXED) ||
                      (thread_mode == CU_STREAM_CAPTURE_MODE_GLOBAL &&
                       g->mode == CU_STREAM_CAPTURE_MODE_GLOBAL);
        if (includes_all_streams || unsafe) {
            g->invalidated = true;
            rejected = true;
        }
    }
    return rejected ? CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED : CUDA_SUCCESS;
}

/* Appending nodes assigns increasing tokens. All edges point from an earlier
 * slot to a later one, so array order is a valid topological order. */
static size_t node_index(CUgraph graph, CUgraphNode token)
{
    size_t first = 0, last = graph->count;
    while (first < last) {
        size_t mid = first + (last - first) / 2;
        if ((uintptr_t)graph->nodes[mid]->handle < (uintptr_t)token)
            first = mid + 1;
        else
            last = mid;
    }
    if (first < graph->count && graph->nodes[first]->handle == token)
        return first;
    return SIZE_MAX;
}

static void free_node(GraphNode *node)
{
    if (--node->references)
        return;
    if (node->allocation)
        nvk_graph_release_allocation(node->allocation, node->type == CU_GRAPH_NODE_TYPE_MEM_FREE);
    free(node->arguments);
    free(node->argument_sizes);
    free(node->packed_arguments);
    if (node->release_owner)
        node->release_owner(node->retained_owner);
    if (node->child_graph)
        delete_graph(node->child_graph);
    free(node);
}

static void release_graph_user_objects(CUgraph graph)
{
    nvk_user_object_set_destroy(graph->user_objects, graph->user_object_count);
    graph->user_objects = NULL;
    graph->user_object_count = 0;
    graph->user_object_capacity = 0;
    for (size_t i = 0; i < graph->count; ++i)
        if (graph->nodes[i]->child_graph)
            release_graph_user_objects(graph->nodes[i]->child_graph);
}

static void release_source_node(GraphNode *node)
{
    /* A retained node keeps its borrowed graph handle live for inspection.
     * Only executable snapshots and active launches keep its object ownership
     * after the node is detached from its source graph. */
    if (node->references > 1 && node->child_graph)
        release_graph_user_objects(node->child_graph);
    free_node(node);
}

static void end_capture(CUgraph graph)
{
    if (!graph->streams)
        return;
    active_captures--;
    if (graph->memory_nodes)
        for (size_t i = graph->capture_start_node_count; i < graph->count; ++i)
            if (graph->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_ALLOC)
                nvk_graph_end_allocation_capture(graph->nodes[i]->allocation);
    while (graph->streams) {
        CudaCaptureStream *s = graph->streams;
        graph->streams = s->next;
        free(s->pending.nodes);
        free(s->edge_data);
        free(s);
    }
    while (graph->events) {
        CapturedEvent *event = graph->events;
        graph->events = event->next;
        free(event->pending.nodes);
        free(event->edge_data);
        free(event);
    }
    free(graph->capture_detached_roots);
    graph->capture_detached_roots = NULL;
    graph->capture_detached_count = 0;
    graph->origin = NULL;
    graph->capture_to_existing_graph = false;
    graph->capture_start_node_count = 0;
}

static void delete_graph(CUgraph graph)
{
    CUgraph *link = &graphs;
    while (*link && *link != graph)
        link = &(*link)->next;
    if (!*link)
        return;
    *link = graph->next;
    end_capture(graph);
    for (size_t i = 0; i < graph->count; ++i)
        release_source_node(graph->nodes[i]);
    nvk_user_object_set_destroy(graph->user_objects, graph->user_object_count);
    free(graph->nodes);
    free(graph->edges);
    free(graph);
}

static void delete_exec_object(CUgraphExec exec)
{
    if (!exec)
        return;
    if (exec->children)
        for (size_t i = 0; i < exec->count; ++i)
            delete_exec_object(exec->children[i]);
    for (size_t i = 0; i < exec->retired_child_count; ++i)
        delete_exec_object(exec->retired_children[i]);
    for (size_t i = 0; i < exec->count; ++i)
        free_node(exec->nodes[i]);
    nvk_user_object_set_destroy(exec->user_objects, exec->user_object_count);
    free(exec->children);
    free(exec->retired_children);
    free(exec->nodes);
    free(exec->source_nodes);
    free(exec->source_node_present);
    free(exec->node_enabled);
    free(exec->edges);
    free(exec->order);
    free(exec);
}

static void delete_exec(CUgraphExec exec)
{
    if (!exec)
        return;
    if (exec->registered) {
        CUgraphExec *link = &executables;
        while (*link && *link != exec)
            link = &(*link)->next;
        if (*link)
            *link = exec->next;
        exec->registered = false;
    }
    delete_exec_object(exec);
}

static CUgraph new_graph(CUcontext context)
{
    CUgraph graph = calloc(1, sizeof(*graph));
    if (!graph)
        return NULL;
    graph->handle = nvk_cuda_handle_token();
    if (!graph->handle) {
        free(graph);
        return NULL;
    }
    graph->context = context;
    graph->next = graphs;
    graphs = graph;
    return graph;
}

static bool reserve_frontier(Frontier *frontier, size_t count)
{
    if (count <= frontier->capacity)
        return true;
    CUgraphNode *nodes = grow_array(frontier->nodes, &frontier->capacity,
                                    count, sizeof(*nodes));
    if (!nodes)
        return false;
    frontier->nodes = nodes;
    return true;
}

static CudaCaptureStream *new_participant(CUgraph graph, CUstream stream, unsigned int flags)
{
    if (!capture_thread) {
        capture_thread = nvk_cuda_handle_token();
        if (!capture_thread)
            return NULL;
    }
    CudaCaptureStream *participant = calloc(1, sizeof(*participant));
    if (!participant)
        return NULL;
    participant->stream = stream;
    participant->thread = capture_thread;
    participant->blocks_legacy = !(flags & CU_STREAM_NON_BLOCKING);
    participant->graph = graph;
    participant->next = graph->streams;
    graph->streams = participant;
    return participant;
}

static CUresult append_node_with_edge_data(CUgraph graph, GraphNode *node,
                            const CUgraphNode *dependencies,
                            const CUgraphEdgeData *edge_data, size_t count)
{
    if (count > graph->count || (count && !dependencies))
        return CUDA_ERROR_INVALID_VALUE;
    size_t *indices = NULL;
    if (count) {
        if (count > SIZE_MAX / sizeof(*indices))
            return CUDA_ERROR_OUT_OF_MEMORY;
        indices = malloc(count * sizeof(*indices));
        if (!indices)
            return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (size_t i = 0; i < count; ++i) {
        size_t index = node_index(graph, dependencies[i]);
        if (index == SIZE_MAX) {
            free(indices);
            return CUDA_ERROR_INVALID_VALUE;
        }
        for (size_t j = 0; j < i; ++j)
            if (indices[j] == index) {
                free(indices);
                return CUDA_ERROR_INVALID_VALUE;
            }
        if (!valid_edge_data_between(graph->nodes[index], node,
                                     edge_data ? &edge_data[i] : NULL)) {
            free(indices);
            return CUDA_ERROR_INVALID_VALUE;
        }
        indices[i] = index;
    }
    if (graph->count == SIZE_MAX || count > SIZE_MAX - graph->edge_count) {
        free(indices);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    GraphNode **nodes = grow_array(graph->nodes, &graph->capacity,
                                   graph->count + 1, sizeof(*nodes));
    if (!nodes) {
        free(indices);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    graph->nodes = nodes;
    if (count) {
        GraphEdge *edges = grow_array(graph->edges, &graph->edge_capacity,
                                      graph->edge_count + count, sizeof(*edges));
        if (!edges) {
            free(indices);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        graph->edges = edges;
    }
    node->handle = nvk_cuda_handle_token();
    if (!node->handle) {
        free(indices);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    const size_t to = graph->count;
    graph->nodes[graph->count++] = node;
    for (size_t i = 0; i < count; ++i)
        graph->edges[graph->edge_count++] = (GraphEdge){
            .from = indices[i], .to = to,
            .data = edge_data ? edge_data[i] : (CUgraphEdgeData){0}
        };
    free(indices);
    if (node->allocation)
        graph->memory_nodes = true;
    return CUDA_SUCCESS;
}

static CUresult append_node(CUgraph graph, GraphNode *node,
                            const CUgraphNode *dependencies, size_t count)
{
    return append_node_with_edge_data(graph, node, dependencies, NULL, count);
}

static GraphNode *new_node(CUgraphNodeType type)
{
    GraphNode *node = calloc(1, sizeof(*node));
    if (node) {
        node->type = type;
        node->references = 1;
    }
    return node;
}

static GraphNode *new_event_node(CUgraphNodeType type, CUevent event)
{
    GraphNode *node = new_node(type);
    if (node)
        node->command.event = event;
    return node;
}

static GraphNode *new_host_node(const CUDA_HOST_NODE_PARAMS *params)
{
    GraphNode *node = new_node(CU_GRAPH_NODE_TYPE_HOST);
    if (node)
        node->command.host = *params;
    return node;
}

static CUresult replace_host_node(GraphNode **slot, const CUDA_HOST_NODE_PARAMS *params)
{
    if (!params || !params->fn)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *original = *slot;
    if (original->references == 1) {
        original->command.host = *params;
        return CUDA_SUCCESS;
    }

    GraphNode *replacement = new_host_node(params);
    if (!replacement)
        return CUDA_ERROR_OUT_OF_MEMORY;
    replacement->handle = original->handle;
    replacement->cloned_from = original->cloned_from;
    CUresult result = retain_cloned_node_owner(original, replacement);
    if (result != CUDA_SUCCESS) {
        free_node(replacement);
        return result;
    }
    *slot = replacement;
    free_node(original);
    return CUDA_SUCCESS;
}

static bool event_node_type(CUgraphNodeType type)
{
    return type == CU_GRAPH_NODE_TYPE_EVENT_RECORD || type == CU_GRAPH_NODE_TYPE_WAIT_EVENT;
}

static bool reserve_capture_edge_data(CudaCaptureStream *target, size_t count)
{
    if (count <= target->edge_capacity)
        return true;
    if (count > SIZE_MAX / sizeof(*target->edge_data))
        return false;
    CUgraphEdgeData *data = realloc(target->edge_data, count * sizeof(*data));
    if (!data)
        return false;
    memset(data + target->edge_capacity, 0,
           (count - target->edge_capacity) * sizeof(*data));
    target->edge_data = data;
    target->edge_capacity = count;
    return true;
}

static CUresult capture_node(CudaCaptureStream *target, GraphNode *node)
{
    CUresult result = CUDA_ERROR_OUT_OF_MEMORY;
    Frontier *pending = &target->pending;
    if (node && reserve_frontier(pending, 1) &&
        reserve_capture_edge_data(target, 1)) {
        result = append_node_with_edge_data(target->graph, node, pending->nodes,
                                            target->edge_data, pending->count);
        if (result == CUDA_SUCCESS) {
            pending->nodes[0] = node->handle;
            pending->count = 1;
            target->edge_data[0] = (CUgraphEdgeData){0};
            return CUDA_SUCCESS;
        }
    }
    if (node)
        free_node(node);
    target->graph->invalidated = true;
    return result;
}

CUgraph nvk_graph_capture_owner(const CudaCaptureStream *target)
{
    return target ? target->graph->handle : NULL;
}

static CUresult create_alloc_node(CUgraph graph, const CUDA_MEM_ALLOC_NODE_PARAMS *params,
                                   GraphNode **out)
{
    if (!params || !params->bytesize ||
        params->poolProps.allocType != CU_MEM_ALLOCATION_TYPE_PINNED ||
        params->accessDescCount > 1 || (params->accessDescCount && !params->accessDescs))
        return CUDA_ERROR_INVALID_VALUE;
    const CUmemPoolProps *props = &params->poolProps;
    if (props->location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
        props->handleTypes != CU_MEM_HANDLE_TYPE_NONE ||
        props->win32SecurityAttributes || props->usage)
        return CUDA_ERROR_NOT_SUPPORTED;
    const unsigned char zero[sizeof(props->reserved)] = {0};
    if (props->location.id != 0 || memcmp(props->reserved, zero, sizeof(zero)) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (props->maxSize && params->bytesize > props->maxSize)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (params->accessDescCount) {
        const CUmemAccessDesc *desc = params->accessDescs;
        if (desc->location.type != CU_MEM_LOCATION_TYPE_DEVICE || desc->location.id != 0 ||
            desc->flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
            return CUDA_ERROR_INVALID_VALUE;
    }
    GraphNode *node = new_node(CU_GRAPH_NODE_TYPE_MEM_ALLOC);
    if (!node)
        return CUDA_ERROR_OUT_OF_MEMORY;
    node->command.allocation.params = *params;
    node->command.allocation.params.accessDescs = NULL;
    if (params->accessDescCount) {
        node->command.allocation.access = *params->accessDescs;
        node->command.allocation.params.accessDescs = &node->command.allocation.access;
    }
    CUresult result = nvk_graph_reserve_allocation(graph->context, graph->handle,
                                                  graph->streams != NULL, params->bytesize,
                                                  &node->allocation,
                                                  &node->command.allocation.params.dptr);
    if (result != CUDA_SUCCESS) {
        free_node(node);
        return result;
    }
    *out = node;
    return CUDA_SUCCESS;
}

static CUresult create_free_node(CUgraph graph, CUdeviceptr address, bool capturing,
                                  GraphNode **out)
{
    CudaGraphAllocation *block = nvk_graph_find_allocation(graph->context, address);
    if (!block)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node = new_node(CU_GRAPH_NODE_TYPE_MEM_FREE);
    if (!node)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (!nvk_graph_hold_free(block, graph->handle, capturing)) {
        free_node(node);
        return CUDA_ERROR_INVALID_VALUE;
    }
    node->allocation = block;
    node->command.free_address = address;
    *out = node;
    return CUDA_SUCCESS;
}

CUresult nvk_graph_capture_alloc(CudaCaptureStream *target, size_t bytes, CUdeviceptr *out)
{
    NVK_CUDA_DRIVER_GUARD();
    const CUDA_MEM_ALLOC_NODE_PARAMS params = {
        .poolProps = { .allocType = CU_MEM_ALLOCATION_TYPE_PINNED,
                       .location = { CU_MEM_LOCATION_TYPE_DEVICE, 0 } },
        .bytesize = bytes
    };
    GraphNode *node;
    CUresult result = create_alloc_node(target->graph, &params, &node);
    if (result != CUDA_SUCCESS) {
        target->graph->invalidated = true;
        return result;
    }
    CUdeviceptr address = node->command.allocation.params.dptr;
    result = capture_node(target, node);
    if (result == CUDA_SUCCESS)
        *out = address;
    return result;
}

CUresult nvk_graph_capture_free(CudaCaptureStream *target, CUdeviceptr address)
{
    NVK_CUDA_DRIVER_GUARD();
    GraphNode *node;
    CUresult result = create_free_node(target->graph, address, true, &node);
    if (result == CUDA_ERROR_INVALID_VALUE)
        return nvk_graph_unsupported(target);
    if (result != CUDA_SUCCESS) {
        target->graph->invalidated = true;
        return result;
    }
    result = capture_node(target, node);
    if (result == CUDA_SUCCESS)
        nvk_graph_end_allocation_capture(node->allocation);
    return result;
}

CUresult nvk_graph_capture_memory(CudaCaptureStream *target, const CudaGraphMemory *command)
{
    NVK_CUDA_DRIVER_GUARD();
    GraphNode *node = new_node(command->operation == GRAPH_FILL
                               ? CU_GRAPH_NODE_TYPE_MEMSET : CU_GRAPH_NODE_TYPE_MEMCPY);
    if (node)
        node->command.memory = *command;
    return capture_node(target, node);
}

CUresult nvk_graph_capture_host(CudaCaptureStream *target, CUhostFn function, void *data)
{
    NVK_CUDA_DRIVER_GUARD();
    CUDA_HOST_NODE_PARAMS params = {.fn = function, .userData = data};
    return capture_node(target, new_host_node(&params));
}

CUresult nvk_graph_capture_kernel(CudaCaptureStream *target,
                                  const CudaGraphKernel *kernel,
                                  const size_t *sizes, void **arguments,
                                  bool arguments_from_extra)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!kernel || (kernel->parameter_count && (!sizes || !arguments)) ||
        kernel->parameter_count > SIZE_MAX / sizeof(void *) ||
        kernel->parameter_count > SIZE_MAX / sizeof(size_t))
        return nvk_graph_unsupported(target);
    size_t bytes = kernel->parameter_count * sizeof(void *);
    for (size_t i = 0; i < kernel->parameter_count; ++i) {
        if (!sizes[i])
            return nvk_graph_unsupported(target);
        if (sizes[i] > SIZE_MAX - bytes)
            return capture_node(target, NULL);
        bytes += sizes[i];
    }
    GraphNode *node = new_node(CU_GRAPH_NODE_TYPE_KERNEL);
    if (!node)
        return capture_node(target, NULL);
    node->command.kernel = *kernel;
    if (bytes) {
        node->arguments = malloc(bytes);
        node->argument_sizes = malloc(kernel->parameter_count * sizeof(size_t));
        if (!node->arguments || !node->argument_sizes) {
            free_node(node);
            return capture_node(target, NULL);
        }
        char *data = (char *)(node->arguments + kernel->parameter_count);
        for (size_t i = 0; i < kernel->parameter_count; ++i) {
            memcpy(data, arguments[i], sizes[i]);
            node->arguments[i] = data;
            node->argument_sizes[i] = sizes[i];
            data += sizes[i];
        }
        node->argument_bytes = bytes;
    }
    if (arguments_from_extra) {
        CUresult result = pack_kernel_arguments(
            kernel->function, (uint32_t)kernel->parameter_count,
            node->argument_sizes, node->arguments,
            &node->packed_arguments, &node->packed_arguments_size);
        if (result != CUDA_SUCCESS) {
            free_node(node);
            return capture_node(target, NULL);
        }
        node->arguments_from_extra = true;
        set_node_extra_options(node);
    }
    return capture_node(target, node);
}

static CapturedEvent *find_captured_event(CUcontext context, CUevent token, CUgraph *owner)
{
    if (!active_captures)
        return NULL;
    for (CUgraph g = graphs; g; g = g->next) {
        if (context && g->context != context)
            continue;
        for (CapturedEvent *e = g->events; e; e = e->next) {
            if (e->event == token) {
                *owner = g;
                return e;
            }
        }
    }
    return NULL;
}

CUresult nvk_graph_record_event(CUcontext context, CUstream stream, CUevent token,
                                bool external, bool *captured)
{
    NVK_CUDA_DRIVER_GUARD();
    CudaCaptureStream *target;
    CUresult result = nvk_graph_capture_target(context, stream, &target);
    if (result != CUDA_SUCCESS)
        return result;
    *captured = target != NULL;
    CUgraph other = NULL;
    CapturedEvent *event = find_captured_event(context, token, &other);
    if (!target && external)
        return CUDA_ERROR_INVALID_VALUE;
    if (!target)
        return event ? CUDA_ERROR_CAPTURED_EVENT : CUDA_SUCCESS;
    CUgraph graph = target->graph;
    if (event && other != graph) {
        graph->invalidated = true;
        other->invalidated = true;
        return CUDA_ERROR_STREAM_CAPTURE_MERGE;
    }
    if (external) {
        result = capture_node(target, new_event_node(CU_GRAPH_NODE_TYPE_EVENT_RECORD, token));
        if (result != CUDA_SUCCESS)
            return result;
    }
    if (!event) {
        event = calloc(1, sizeof(*event));
        if (!event) {
            graph->invalidated = true;
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        event->event = token;
        event->next = graph->events;
        graph->events = event;
    }
    const size_t count = target->pending.count;
    CUgraphNode *nodes = NULL;
    CUgraphEdgeData *edge_data = NULL;
    if (count) {
        nodes = malloc(count * sizeof(*nodes));
        edge_data = malloc(count * sizeof(*edge_data));
        if (!nodes || !edge_data) {
            free(nodes);
            free(edge_data);
            graph->invalidated = true;
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        memcpy(nodes, target->pending.nodes, count * sizeof(*nodes));
        memcpy(edge_data, target->edge_data, count * sizeof(*edge_data));
    }
    free(event->pending.nodes);
    free(event->edge_data);
    event->pending.nodes = nodes;
    event->pending.count = count;
    event->pending.capacity = count;
    event->edge_data = edge_data;
    return CUDA_SUCCESS;
}

CUresult nvk_graph_wait_event(CUcontext context, CUstream stream, CUevent token,
                              bool previously_recorded, bool external, bool *captured)
{
    NVK_CUDA_DRIVER_GUARD();
    CudaCaptureStream *target;
    CUresult result = nvk_graph_capture_target(context, stream, &target);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph owner = NULL;
    CapturedEvent *event = find_captured_event(NULL, token, &owner);
    *captured = target || event;
    if (external) {
        if (!target)
            return CUDA_ERROR_INVALID_VALUE;
        if (target->graph != owner)
            return capture_node(target, new_event_node(CU_GRAPH_NODE_TYPE_WAIT_EVENT, token));
    }
    if (!event) {
        if (target && previously_recorded) {
            target->graph->invalidated = true;
            return CUDA_ERROR_STREAM_CAPTURE_ISOLATION;
        }
        return CUDA_SUCCESS;
    }
    if (owner->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (owner->context != context)
        return CUDA_ERROR_STREAM_CAPTURE_ISOLATION;
    if (target && target->graph != owner) {
        target->graph->invalidated = true;
        owner->invalidated = true;
        return CUDA_ERROR_STREAM_CAPTURE_MERGE;
    }
    if (legacy(stream))
        return CUDA_ERROR_STREAM_CAPTURE_IMPLICIT;
    if (!target) {
        unsigned int flags;
        result = cuStreamGetFlags(stream, &flags);
        if (result != CUDA_SUCCESS)
            return result;
        target = new_participant(owner, stream, flags);
        if (!target) {
            owner->invalidated = true;
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    Frontier *pending = &target->pending;
    CUgraphNode *nodes = NULL;
    CUgraphEdgeData *edge_data = NULL;
    size_t count = 0;
    result = nvk_capture_dependencies_build(
        pending->nodes, target->edge_data, pending->count,
        event->pending.nodes, event->edge_data, event->pending.count,
        CU_STREAM_ADD_CAPTURE_DEPENDENCIES, &nodes, &edge_data, &count);
    if (result != CUDA_SUCCESS) {
        owner->invalidated = true;
        return result;
    }
    free(pending->nodes);
    free(target->edge_data);
    pending->nodes = nodes;
    pending->count = count;
    pending->capacity = count;
    target->edge_data = edge_data;
    target->edge_capacity = count;
    return external ? capture_node(target, new_event_node(CU_GRAPH_NODE_TYPE_WAIT_EVENT, token))
                    : CUDA_SUCCESS;
}

CUresult nvk_graph_check_event(CUcontext context, CUevent token)
{
    NVK_CUDA_DRIVER_GUARD();
    CUgraph graph = NULL;
    if (!find_captured_event(context, token, &graph))
        return CUDA_SUCCESS;
    graph->invalidated = true;
    return CUDA_ERROR_CAPTURED_EVENT;
}

void nvk_graph_destroy_event(CUcontext context, CUevent token)
{
    CUgraph graph = NULL;
    CapturedEvent *event = find_captured_event(context, token, &graph);
    if (!event)
        return;
    CapturedEvent **link = &graph->events;
    while (*link != event)
        link = &(*link)->next;
    *link = event->next;
    free(event->pending.nodes);
    free(event->edge_data);
    free(event);
}

void nvk_graph_destroy_stream(CUcontext context, CUstream stream)
{
    CudaCaptureStream *target;
    if (find_capture(context, stream, &target) != CUDA_SUCCESS || !target)
        return;
    if (target->graph->origin == target)
        delete_graph(target->graph);
    else
        target->graph->invalidated = true;
}

void nvk_graph_destroy_context(CUcontext context)
{
    for (CUgraphExec exec = executables, next; exec; exec = next) {
        next = exec->next;
        if (exec->context == context)
            delete_exec(exec);
    }
    /* Embedded graphs are owned by their child node; let the root graph/node
     * release them recursively after executable snapshots drop their refs. */
    for (;;) {
        CUgraph root = NULL;
        for (CUgraph graph = graphs; graph; graph = graph->next)
            if (graph->context == context && !graph->embedded) {
                root = graph;
                break;
            }
        if (!root)
            break;
        delete_graph(root);
    }
    /* Context teardown also cleans any defensive orphan left by partial
     * construction or an earlier owner failure. */
    for (;;) {
        CUgraph orphan = NULL;
        for (CUgraph graph = graphs; graph; graph = graph->next)
            if (graph->context == context) {
                orphan = graph;
                break;
            }
        if (!orphan)
            break;
        delete_graph(orphan);
    }
}

CUresult cuStreamBeginCapture_v2(CUstream stream, CUstreamCaptureMode mode)
{
    NVK_CUDA_DRIVER_GUARD();
    if (legacy(stream) || mode < CU_STREAM_CAPTURE_MODE_GLOBAL ||
        mode > CU_STREAM_CAPTURE_MODE_RELAXED)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    unsigned int flags;
    CUresult result = stream_context(stream, &context, &flags);
    if (result != CUDA_SUCCESS)
        return result;
    CudaCaptureStream *existing;
    result = find_capture(context, stream, &existing);
    if (result != CUDA_SUCCESS)
        return result;
    if (existing)
        return CUDA_ERROR_ILLEGAL_STATE;
    CUgraph graph = new_graph(context);
    if (!graph)
        return CUDA_ERROR_OUT_OF_MEMORY;
    CudaCaptureStream *origin = new_participant(graph, stream, flags);
    if (!origin) {
        delete_graph(graph);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    graph->origin = origin;
    graph->mode = mode;
    active_captures++;
    return CUDA_SUCCESS;
}

static bool capture_graph_node_type(void *context, CUgraphNode handle,
                                    CUgraphNodeType *type_out)
{
    CUgraph graph = context;
    const size_t index = node_index(graph, handle);
    if (index == SIZE_MAX)
        return false;
    *type_out = graph->nodes[index]->type;
    return true;
}

CUresult cuStreamBeginCaptureToGraph(CUstream stream, CUgraph graph_handle,
    const CUgraphNode *dependencies, const CUgraphEdgeData *dependency_data,
    size_t count, CUstreamCaptureMode mode)
{
    NVK_CUDA_DRIVER_GUARD();
    if (legacy(stream) || mode < CU_STREAM_CAPTURE_MODE_GLOBAL ||
        mode > CU_STREAM_CAPTURE_MODE_RELAXED || (count && !dependencies))
        return CUDA_ERROR_INVALID_VALUE;

    CUcontext context;
    unsigned int flags;
    CUresult result = stream_context(stream, &context, &flags);
    if (result != CUDA_SUCCESS)
        return result;

    CudaCaptureStream *existing;
    result = find_capture(context, stream, &existing);
    if (result != CUDA_SUCCESS)
        return result;
    if (existing)
        return CUDA_ERROR_INVALID_VALUE;

    CUgraph graph = find_graph(context, graph_handle);
    if (!graph || graph->streams || graph->invalidated)
        return CUDA_ERROR_INVALID_VALUE;

    CUgraphNode *pending_nodes = NULL;
    CUgraphEdgeData *pending_data = NULL;
    result = nvk_capture_graph_dependencies_build(
        capture_graph_node_type, graph, dependencies, dependency_data, count,
        &pending_nodes, &pending_data);
    if (result != CUDA_SUCCESS)
        return result;

    CudaCaptureStream *origin = new_participant(graph, stream, flags);
    if (!origin) {
        free(pending_nodes);
        free(pending_data);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    origin->pending.nodes = pending_nodes;
    origin->pending.count = count;
    origin->pending.capacity = count;
    origin->edge_data = pending_data;
    origin->edge_capacity = count;
    graph->origin = origin;
    graph->mode = mode;
    graph->capture_to_existing_graph = true;
    graph->capture_start_node_count = graph->count;
    active_captures++;
    return CUDA_SUCCESS;
}

static CUresult check_joined(CudaCaptureStream *origin)
{
    CUgraph graph = origin->graph;
    /* A non-default dependency must be connected to a captured node. */
    for (CudaCaptureStream *stream = graph->streams; stream; stream = stream->next)
        for (size_t i = 0; i < stream->pending.count; ++i)
            if (stream->edge_data[i].type != CU_GRAPH_DEPENDENCY_TYPE_DEFAULT)
                return CUDA_ERROR_STREAM_CAPTURE_UNJOINED;
    if (!graph->count || (graph->streams == origin && !origin->next))
        return CUDA_SUCCESS;
    bool *reached = calloc(graph->count, sizeof(*reached));
    if (!reached)
        return CUDA_ERROR_OUT_OF_MEMORY;
    size_t *order = NULL;
    CUresult result = graph_topological_order(graph->count, graph->edges,
                                              graph->edge_count, &order);
    if (result != CUDA_SUCCESS) {
        free(reached);
        return result;
    }
    for (size_t i = 0; i < origin->pending.count; ++i) {
        const size_t index = node_index(graph, origin->pending.nodes[i]);
        if (index != SIZE_MAX)
            reached[index] = true;
    }
    for (size_t i = 0; i < graph->capture_detached_count; ++i) {
        const size_t index = node_index(graph, graph->capture_detached_roots[i]);
        if (index != SIZE_MAX)
            reached[index] = true;
    }
    for (size_t i = graph->count; i-- > 0;) {
        const size_t dependent = order[i];
        if (reached[dependent])
            for (size_t j = 0; j < graph->edge_count; ++j)
                if (graph->edges[j].to == dependent &&
                    graph->edges[j].data.type == CU_GRAPH_DEPENDENCY_TYPE_DEFAULT)
                    reached[graph->edges[j].from] = true;
    }
    free(order);
    result = CUDA_SUCCESS;
    for (CudaCaptureStream *s = graph->streams; s; s = s->next)
        for (size_t i = 0; i < s->pending.count; ++i) {
            const size_t index = node_index(graph, s->pending.nodes[i]);
            if (index == SIZE_MAX || !reached[index])
                result = CUDA_ERROR_STREAM_CAPTURE_UNJOINED;
        }
    free(reached);
    return result;
}

CUresult cuStreamEndCapture(CUstream stream, CUgraph *out)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (legacy(stream))
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    unsigned int flags;
    CUresult result = stream_context(stream, &context, &flags);
    if (result != CUDA_SUCCESS)
        return result;
    CudaCaptureStream *target;
    result = find_capture(context, stream, &target);
    if (result != CUDA_SUCCESS)
        return result;
    if (!target || target->graph->origin != target)
        return CUDA_ERROR_STREAM_CAPTURE_UNMATCHED;
    CUgraph graph = target->graph;
    if (graph->mode != CU_STREAM_CAPTURE_MODE_RELAXED &&
        target->thread != capture_thread)
        return CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD;
    result = graph->invalidated ? CUDA_ERROR_STREAM_CAPTURE_INVALIDATED : check_joined(target);
    if (result == CUDA_SUCCESS) {
        end_capture(graph);
        *out = graph->handle;
    } else if (graph->capture_to_existing_graph) {
        /* The caller supplied and owns this graph. End the failed capture but
         * preserve the handle so the caller can inspect or destroy it. */
        graph->invalidated = true;
        end_capture(graph);
        *out = NULL;
    } else {
        delete_graph(graph);
    }
    return result;
}

static CUresult update_capture_dependencies(CUstream stream,
    CUgraphNode *dependencies, const CUgraphEdgeData *dependency_data,
    size_t count, unsigned int flags)
{
    if ((count && !dependencies) || flags > CU_STREAM_SET_CAPTURE_DEPENDENCIES)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    unsigned int stream_flags;
    CUresult result = stream_context(stream, &context, &stream_flags);
    if (result != CUDA_SUCCESS)
        return result;
    (void)stream_flags;
    CudaCaptureStream *target;
    result = find_capture(context, stream, &target);
    if (result != CUDA_SUCCESS)
        return result;
    if (!target)
        return CUDA_ERROR_ILLEGAL_STATE;
    if (target->graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;

    for (size_t i = 0; i < count; ++i) {
        const size_t index = node_index(target->graph, dependencies[i]);
        if (index == SIZE_MAX ||
            !valid_edge_data_between(target->graph->nodes[index], NULL,
                                     dependency_data ? &dependency_data[i] : NULL))
            return CUDA_ERROR_INVALID_VALUE;
    }
    CUgraphNode *nodes = NULL;
    CUgraphEdgeData *edge_data = NULL;
    size_t updated_count = 0;
    result = nvk_capture_dependencies_build(
        target->pending.nodes, target->edge_data, target->pending.count,
        dependencies, dependency_data, count, flags,
        &nodes, &edge_data, &updated_count);
    if (result != CUDA_SUCCESS)
        return result;

    CUgraphNode *detached_roots = NULL;
    size_t detached_count = target->graph->capture_detached_count;
    /* Only the capture origin's old dependencies were joined back to it. */
    const bool replace_detached = flags == CU_STREAM_SET_CAPTURE_DEPENDENCIES &&
                                  target == target->graph->origin;
    if (replace_detached) {
        result = nvk_capture_detached_roots_build(
            target->graph->capture_detached_roots,
            target->graph->capture_detached_count,
            target->pending.nodes, target->edge_data, target->pending.count,
            nodes, updated_count, &detached_roots, &detached_count);
        if (result != CUDA_SUCCESS) {
            free(nodes);
            free(edge_data);
            return result;
        }
    }

    free(target->pending.nodes);
    free(target->edge_data);
    if (replace_detached) {
        free(target->graph->capture_detached_roots);
        target->graph->capture_detached_roots = detached_roots;
        target->graph->capture_detached_count = detached_count;
    }
    target->pending.nodes = nodes;
    target->pending.count = updated_count;
    target->pending.capacity = updated_count;
    target->edge_data = edge_data;
    target->edge_capacity = updated_count;
    return CUDA_SUCCESS;
}

CUresult cuStreamUpdateCaptureDependencies(CUstream stream,
    CUgraphNode *dependencies, size_t count, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    return update_capture_dependencies(stream, dependencies, NULL, count, flags);
}

CUresult cuStreamUpdateCaptureDependencies_v2(CUstream stream,
    CUgraphNode *dependencies, const CUgraphEdgeData *dependency_data,
    size_t count, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    return update_capture_dependencies(stream, dependencies, dependency_data,
                                       count, flags);
}

CUresult cuStreamGetCaptureInfo_v3(CUstream stream, CUstreamCaptureStatus *status,
    unsigned long long *id, CUgraph *graph, const CUgraphNode **dependencies,
    const CUgraphEdgeData **edge_data, size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!status || (edge_data && !dependencies))
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    unsigned int flags;
    CUresult result = stream_context(stream, &context, &flags);
    if (result != CUDA_SUCCESS)
        return result;
    CudaCaptureStream *target;
    result = find_capture(context, stream, &target);
    if (result != CUDA_SUCCESS)
        return result;
    if (!target) {
        *status = CU_STREAM_CAPTURE_STATUS_NONE;
        return CUDA_SUCCESS;
    }
    if (target->graph->invalidated) {
        *status = CU_STREAM_CAPTURE_STATUS_INVALIDATED;
        return CUDA_SUCCESS;
    }
    const size_t size = target->pending.count;
    if (dependencies && !edge_data) {
        const CUgraphEdgeData zero = {0};
        for (size_t i = 0; i < size; ++i)
            if (!same_edge_data(&target->edge_data[i], &zero))
                return CUDA_ERROR_LOSSY_QUERY;
    }
    *status = CU_STREAM_CAPTURE_STATUS_ACTIVE;
    if (edge_data)
        *edge_data = size ? target->edge_data : NULL;
    if (id)
        *id = (unsigned long long)(uintptr_t)target->graph->handle;
    if (graph)
        *graph = target->graph->handle;
    if (dependencies)
        *dependencies = target->pending.count ? target->pending.nodes : NULL;
    if (count)
        *count = target->pending.count;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetCaptureInfo_v2(CUstream stream, CUstreamCaptureStatus *status,
                                  unsigned long long *id, CUgraph *graph,
                                  const CUgraphNode **dependencies, size_t *count)
{
    return cuStreamGetCaptureInfo_v3(stream, status, id, graph, dependencies, NULL, count);
}

CUresult cuStreamIsCapturing(CUstream stream, CUstreamCaptureStatus *status)
{
    return cuStreamGetCaptureInfo_v2(stream, status, NULL, NULL, NULL, NULL);
}

CUresult cuThreadExchangeStreamCaptureMode(CUstreamCaptureMode *mode)
{
    if (!mode || *mode < CU_STREAM_CAPTURE_MODE_GLOBAL ||
        *mode > CU_STREAM_CAPTURE_MODE_RELAXED)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUstreamCaptureMode previous = thread_mode;
    thread_mode = *mode;
    *mode = previous;
    return CUDA_SUCCESS;
}

CUresult cuGraphCreate(CUgraph *out, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out || flags)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = new_graph(context);
    if (!graph)
        return CUDA_ERROR_OUT_OF_MEMORY;
    *out = graph->handle;
    return CUDA_SUCCESS;
}

CUresult cuGraphRetainUserObject(CUgraph graph_handle, CUuserObject object,
                                 unsigned int count, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!object || !count || count > INT_MAX ||
        (flags & ~CU_GRAPH_USER_OBJECT_MOVE))
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, graph_handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    return nvk_user_object_set_add(&graph->user_objects,
                                   &graph->user_object_count,
                                   &graph->user_object_capacity,
                                   object, count,
                                   (flags & CU_GRAPH_USER_OBJECT_MOVE) != 0);
}

CUresult cuGraphReleaseUserObject(CUgraph graph_handle, CUuserObject object,
                                  unsigned int count)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!object || !count || count > INT_MAX)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, graph_handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    size_t index = 0;
    for (; index < graph->user_object_count; ++index)
        if (graph->user_objects[index].object == object)
            break;
    if (index == graph->user_object_count ||
        graph->user_objects[index].count < count)
        return CUDA_ERROR_INVALID_VALUE;
    result = nvk_user_object_graph_release(object, count);
    if (result != CUDA_SUCCESS)
        return result;
    graph->user_objects[index].count -= count;
    if (!graph->user_objects[index].count) {
        memmove(&graph->user_objects[index], &graph->user_objects[index + 1],
                (graph->user_object_count - index - 1) *
                    sizeof(*graph->user_objects));
        --graph->user_object_count;
    }
    return CUDA_SUCCESS;
}

CUresult cuGraphDestroy(CUgraph handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    /* cuda/cuGraphChildGraphNodeGetGraph returns a borrowed handle. The node
     * owns this graph and releases it when its last graph/exec ref is freed. */
    if (!graph || graph->embedded)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->streams)
        return CUDA_ERROR_ILLEGAL_STATE;
    delete_graph(graph);
    return CUDA_SUCCESS;
}

CUresult cuGraphDestroyNode(CUgraphNode handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUgraph graph = NULL;
    size_t removed_index = SIZE_MAX;
    GraphNode *removed = NULL;
    CUresult result = locate_graph_node(handle, &graph, &removed_index, &removed);
    if (result != CUDA_SUCCESS)
        return result;
    if (graph->streams)
        return CUDA_ERROR_ILLEGAL_STATE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (graph->memory_nodes)
        return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < graph->count; ++i)
        if (graph->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_ALLOC ||
            graph->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_FREE)
            return CUDA_ERROR_INVALID_VALUE;

    for (CUgraphExec exec = executables; exec; exec = exec->next) {
        if (exec->source_graph != graph->handle || !exec->source_nodes ||
            !exec->source_node_present)
            continue;
        for (size_t i = 0; i < exec->count; ++i)
            if (exec->source_nodes[i] == handle)
                exec->source_node_present[i] = false;
    }

    size_t kept_edges = 0;
    for (size_t i = 0; i < graph->edge_count; ++i) {
        GraphEdge edge = graph->edges[i];
        if (edge.from == removed_index || edge.to == removed_index)
            continue;
        if (edge.from > removed_index)
            --edge.from;
        if (edge.to > removed_index)
            --edge.to;
        graph->edges[kept_edges++] = edge;
    }
    graph->edge_count = kept_edges;
    if (removed_index + 1 < graph->count)
        memmove(&graph->nodes[removed_index], &graph->nodes[removed_index + 1],
                (graph->count - removed_index - 1) * sizeof(*graph->nodes));
    --graph->count;

    /* Executable graphs own independent edge arrays and retain their node
     * objects. Releasing this graph's reference preserves those snapshots. */
    release_source_node(removed);
    return CUDA_SUCCESS;
}

CUresult cuGraphAddChildGraphNode(CUgraphNode *out, CUgraph graph_handle,
                                  const CUgraphNode *dependencies, size_t count,
                                  CUgraph child_handle)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;

    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, graph_handle);
    CUgraph child = find_graph(context, child_handle);
    if (!graph || !child || graph->streams || child->streams)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->invalidated || child->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;

    /* CUDA clones a child graph at add time and rejects allocation/free nodes.
     * Preserve that snapshot independently from both input graph lifetimes. */
    if (child->memory_nodes)
        return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < child->count; ++i)
        if (child->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_ALLOC ||
            child->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_FREE)
            return CUDA_ERROR_INVALID_VALUE;

    CUgraph embedded = NULL;
    if (graph->depth >= CUDA_GRAPH_MAX_NESTING)
        return CUDA_ERROR_INVALID_VALUE;
    result = clone_graph_object(child, true, graph->depth + 1, &embedded);
    if (result != CUDA_SUCCESS)
        return result;
    GraphNode *node = new_node(CU_GRAPH_NODE_TYPE_GRAPH);
    if (!node) {
        delete_graph(embedded);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    node->child_graph = embedded;
    result = append_node(graph, node, dependencies, count);
    if (result != CUDA_SUCCESS) {
        free_node(node);
        return result;
    }
    *out = node->handle;
    return CUDA_SUCCESS;
}

CUresult cuGraphChildGraphNodeGetGraph(CUgraphNode handle, CUgraph *child_graph)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!child_graph)
        return CUDA_ERROR_INVALID_VALUE;
    *child_graph = NULL;
    GraphNode *node = NULL;
    CUresult result = get_graph_node(handle, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_GRAPH || !node->child_graph)
        return CUDA_ERROR_INVALID_VALUE;
    *child_graph = node->child_graph->handle;
    return CUDA_SUCCESS;
}

static CUresult graph_add_kernel_node(
    CUgraphNode *out, CUgraph handle, const CUgraphNode *dependencies,
    size_t count, CUfunction function, unsigned int grid_x,
    unsigned int grid_y, unsigned int grid_z, unsigned int block_x,
    unsigned int block_y, unsigned int block_z,
    unsigned int shared_memory_bytes, void **kernel_params, void **extra)
{
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (!function)
        return CUDA_ERROR_INVALID_VALUE;
    if (kernel_params && extra)
        return CUDA_ERROR_INVALID_VALUE;
    if (!grid_x || !grid_y || !grid_z || !block_x || !block_y || !block_z)
        return CUDA_ERROR_INVALID_VALUE;

    CUcontext context = NULL;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;

    const void *identity = NULL;
    result = nvk_graph_kernel_get_identity(context, function, &identity);
    if (result != CUDA_SUCCESS)
        return result;
    uint32_t parameter_count = 0;
    result = nvkCuFunctionGetParameterCount(function, &parameter_count);
    if (result != CUDA_SUCCESS)
        return result;

    if (shared_memory_bytes) {
        int max_shared = 0;
        result = cuFuncGetAttribute(&max_shared,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, function);
        if (result == CUDA_SUCCESS && max_shared >= 0 &&
            shared_memory_bytes > (unsigned int)max_shared)
            return CUDA_ERROR_INVALID_VALUE;
        if (result == CUDA_ERROR_INVALID_CONTEXT ||
            result == CUDA_ERROR_INVALID_HANDLE)
            return result;
    }

    void **arguments = NULL;
    size_t *argument_sizes = NULL;
    size_t argument_bytes = 0;
    void *packed_arguments = NULL;
    size_t packed_arguments_size = 0;
    result = copy_kernel_arguments(function, parameter_count, kernel_params, extra,
                                   &arguments, &argument_sizes,
                                   &argument_bytes, &packed_arguments,
                                   &packed_arguments_size);
    if (result != CUDA_SUCCESS) {
        free(arguments);
        free(argument_sizes);
        return result;
    }

    GraphNode *node = new_node(CU_GRAPH_NODE_TYPE_KERNEL);
    if (!node) {
        free(arguments);
        free(argument_sizes);
        free(packed_arguments);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    const NvkCudaGraphRuntimeFunctionToken runtime_token =
        nvk_graph_runtime_function_token_current();
    node->command.kernel = (CudaGraphKernel){
        .function = function,
        .identity = identity,
        .runtime_function_token = runtime_token.token,
        .runtime_function_kind = runtime_token.kind,
        .grid = { grid_x, grid_y, grid_z },
        .block = { block_x, block_y, block_z },
        .shared = shared_memory_bytes,
        .parameter_count = parameter_count
    };
    node->arguments = arguments;
    node->argument_sizes = argument_sizes;
    node->argument_bytes = argument_bytes;
    node->arguments_from_extra = extra != NULL;
    node->packed_arguments = packed_arguments;
    node->packed_arguments_size = packed_arguments_size;
    set_node_extra_options(node);
    result = append_node(graph, node, dependencies, count);
    if (result != CUDA_SUCCESS) {
        free_node(node);
        return result;
    }
    *out = node->handle;
    return CUDA_SUCCESS;
}

#ifdef cuGraphAddKernelNode
#undef cuGraphAddKernelNode
#endif

static CUresult resolve_graph_kernel_function(const CUDA_KERNEL_NODE_PARAMS_v2 *params,
                                              CUfunction *function)
{
    if (params->func) {
        *function = params->func;
        return CUDA_SUCCESS;
    }
    if (!params->kern)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context = NULL;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    if (params->ctx && params->ctx != context)
        return CUDA_ERROR_INVALID_CONTEXT;
    return cuKernelGetFunction(function, params->kern);
}

CUresult cuGraphAddKernelNode(CUgraphNode *out, CUgraph graph,
                              const CUgraphNode *dependencies, size_t count,
                              const CUDA_KERNEL_NODE_PARAMS_v1 *candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (!candidate)
        return CUDA_ERROR_INVALID_VALUE;
    CUDA_KERNEL_NODE_PARAMS_v1 params;
    memcpy(&params, candidate, sizeof(params));
    return graph_add_kernel_node(
        out, graph, dependencies, count, params.func,
        params.gridDimX, params.gridDimY, params.gridDimZ,
        params.blockDimX, params.blockDimY, params.blockDimZ,
        params.sharedMemBytes, params.kernelParams, params.extra);
}

CUresult cuGraphAddKernelNode_v2(CUgraphNode *out, CUgraph graph,
                                 const CUgraphNode *dependencies, size_t count,
                                 const CUDA_KERNEL_NODE_PARAMS_v2 *candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (!candidate)
        return CUDA_ERROR_INVALID_VALUE;
    CUDA_KERNEL_NODE_PARAMS_v2 params;
    memcpy(&params, candidate, sizeof(params));

    CUfunction function = NULL;
    CUresult result = resolve_graph_kernel_function(&params, &function);
    if (result != CUDA_SUCCESS)
        return result;
    return graph_add_kernel_node(
        out, graph, dependencies, count, function,
        params.gridDimX, params.gridDimY, params.gridDimZ,
        params.blockDimX, params.blockDimY, params.blockDimZ,
        params.sharedMemBytes, params.kernelParams, params.extra);
}

CUresult cuGraphAddHostNode(CUgraphNode *out, CUgraph handle,
                            const CUgraphNode *dependencies, size_t count,
                            const CUDA_HOST_NODE_PARAMS *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (!params || !params->fn)
        return CUDA_ERROR_INVALID_VALUE;

    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;

    GraphNode *node = new_host_node(params);
    if (!node)
        return CUDA_ERROR_OUT_OF_MEMORY;
    result = append_node(graph, node, dependencies, count);
    if (result != CUDA_SUCCESS) {
        free_node(node);
        return result;
    }
    *out = node->handle;
    return CUDA_SUCCESS;
}

CUresult cuGraphHostNodeGetParams(CUgraphNode handle, CUDA_HOST_NODE_PARAMS *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node = NULL;
    CUresult result = get_graph_node(handle, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_HOST)
        return CUDA_ERROR_INVALID_VALUE;
    *params = node->command.host;
    return CUDA_SUCCESS;
}

CUresult cuGraphHostNodeSetParams(CUgraphNode handle, const CUDA_HOST_NODE_PARAMS *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params || !params->fn)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph graph = NULL;
    size_t index = 0;
    GraphNode *node = NULL;
    CUresult result = locate_graph_node(handle, &graph, &index, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_HOST)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->streams)
        return CUDA_ERROR_ILLEGAL_STATE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    return replace_host_node(&graph->nodes[index], params);
}

static CUresult replace_node_child_graph(GraphNode **slot, CUgraph candidate,
                                         unsigned depth)
{
    if (!slot || !*slot || (*slot)->type != CU_GRAPH_NODE_TYPE_GRAPH ||
        !candidate)
        return CUDA_ERROR_INVALID_VALUE;

    GraphNode *original = *slot;
    CUgraph replacement = NULL;
    CUresult result = clone_graph_object(candidate, true, depth, &replacement);
    if (result != CUDA_SUCCESS)
        return result;

    if (original->references == 1) {
        CUgraph previous = original->child_graph;
        original->child_graph = replacement;
        if (previous)
            delete_graph(previous);
        return CUDA_SUCCESS;
    }

    /* Executables retain immutable node snapshots. Replace the source graph's
     * node object while preserving its public token; old executables continue
     * to own and execute their original child graph. */
    GraphNode *copy = new_node(CU_GRAPH_NODE_TYPE_GRAPH);
    if (!copy) {
        delete_graph(replacement);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    copy->handle = original->handle;
    copy->cloned_from = original->cloned_from;
    copy->child_graph = replacement;
    result = retain_cloned_node_owner(original, copy);
    if (result != CUDA_SUCCESS) {
        free_node(copy);
        return result;
    }
    *slot = copy;
    release_source_node(original);
    return CUDA_SUCCESS;
}

CUresult cuGraphNodeSetParams(CUgraphNode handle, CUgraphNodeParams *node_params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!node_params)
        return CUDA_ERROR_INVALID_VALUE;

    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;

    CUgraph graph = NULL;
    GraphNode *node = NULL;
    size_t index = 0;
    result = locate_graph_node(handle, &graph, &index, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (!graph || !node)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->streams)
        return CUDA_ERROR_ILLEGAL_STATE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;

    /* Copy the complete public ABI before inspecting it. CUDA requires every
     * reserved and padding byte to be zero, including padding inside graph. */
    CUgraphNodeParams params;
    memcpy(&params, node_params, sizeof(params));
    if (params.type != node->type)
        return CUDA_ERROR_INVALID_VALUE;
    if (params.type == CU_GRAPH_NODE_TYPE_HOST) {
        CUgraphNodeParams expected;
        memset(&expected, 0, sizeof(expected));
        expected.type = CU_GRAPH_NODE_TYPE_HOST;
        expected.host = params.host;
        if (memcmp(&params, &expected, sizeof(params)) != 0)
            return CUDA_ERROR_INVALID_VALUE;
        CUDA_HOST_NODE_PARAMS host = {.fn = params.host.fn, .userData = params.host.userData};
        return replace_host_node(&graph->nodes[index], &host);
    }
    if (params.type == CU_GRAPH_NODE_TYPE_MEM_ALLOC ||
        params.type == CU_GRAPH_NODE_TYPE_MEM_FREE)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (params.type != CU_GRAPH_NODE_TYPE_GRAPH)
        return CUDA_ERROR_NOT_SUPPORTED;

    CUgraphNodeParams expected;
    memset(&expected, 0, sizeof(expected));
    expected.type = CU_GRAPH_NODE_TYPE_GRAPH;
    expected.graph.graph = params.graph.graph;
    expected.graph.ownership = params.graph.ownership;
    if (memcmp(&params, &expected, sizeof(params)) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (params.graph.ownership == CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (params.graph.ownership != CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE)
        return CUDA_ERROR_INVALID_VALUE;

    CUgraph candidate = find_graph(context, params.graph.graph);
    if (!candidate || candidate->streams)
        return CUDA_ERROR_INVALID_VALUE;
    if (candidate->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;

    GraphNode **slot = find_node_slot(context, handle);
    if (!slot || *slot != node)
        return CUDA_ERROR_INVALID_VALUE;
    return replace_node_child_graph(slot, candidate, graph->depth + 1);
}

static bool same_cudnn_kernel_shape(const GraphNode *left,
                                   const GraphNode *right)
{
    const CudaGraphKernel *a = &left->command.kernel;
    const CudaGraphKernel *b = &right->command.kernel;
    return left->type == CU_GRAPH_NODE_TYPE_KERNEL &&
           right->type == CU_GRAPH_NODE_TYPE_KERNEL &&
           a->function == b->function && a->identity == b->identity &&
           a->parameter_count == b->parameter_count &&
           a->grid[0] == b->grid[0] && a->grid[1] == b->grid[1] &&
           a->grid[2] == b->grid[2] && a->block[0] == b->block[0] &&
           a->block[1] == b->block[1] && a->block[2] == b->block[2] &&
           a->shared == b->shared &&
           left->argument_bytes == right->argument_bytes;
}

static CUresult clone_kernel_node(const GraphNode *source, CUgraphNode handle,
                                  void *owner,
                                  CudaGraphOwnerRetainFn retain_owner,
                                  CudaGraphOwnerReleaseFn release_owner,
                                  GraphNode **out)
{
    if (!source || !out || source->type != CU_GRAPH_NODE_TYPE_KERNEL)
        return CUDA_ERROR_NOT_SUPPORTED;
    *out = NULL;
    GraphNode *clone = new_node(source->type);
    if (!clone)
        return CUDA_ERROR_OUT_OF_MEMORY;
    clone->handle = handle;
    clone->command.kernel = source->command.kernel;
    clone->argument_bytes = source->argument_bytes;
    clone->arguments_from_extra = source->arguments_from_extra;

    const size_t count = source->command.kernel.parameter_count;
    if (count) {
        if (!source->arguments || !source->argument_sizes ||
            count > SIZE_MAX / sizeof(void *) ||
            count > SIZE_MAX / sizeof(size_t) ||
            source->argument_bytes < count * sizeof(void *)) {
            free_node(clone);
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        clone->arguments = malloc(source->argument_bytes);
        clone->argument_sizes = malloc(count * sizeof(size_t));
        if (!clone->arguments || !clone->argument_sizes) {
            free_node(clone);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        size_t total = count * sizeof(void *);
        for (size_t i = 0; i < count; ++i) {
            const size_t bytes = source->argument_sizes[i];
            if (!bytes || !source->arguments[i] || bytes > SIZE_MAX - total) {
                free_node(clone);
                return CUDA_ERROR_NOT_SUPPORTED;
            }
            total += bytes;
        }
        if (total != source->argument_bytes) {
            free_node(clone);
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        char *data = (char *)(clone->arguments + count);
        for (size_t i = 0; i < count; ++i) {
            const size_t bytes = source->argument_sizes[i];
            memcpy(data, source->arguments[i], bytes);
            clone->arguments[i] = data;
            clone->argument_sizes[i] = bytes;
            data += bytes;
        }
    } else if (source->argument_bytes) {
        free_node(clone);
        return CUDA_ERROR_NOT_SUPPORTED;
    }

    if (source->packed_arguments_size) {
        if (!source->arguments_from_extra || !source->packed_arguments) {
            free_node(clone);
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        clone->packed_arguments = malloc(source->packed_arguments_size);
        if (!clone->packed_arguments) {
            free_node(clone);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        memcpy(clone->packed_arguments, source->packed_arguments,
               source->packed_arguments_size);
        clone->packed_arguments_size = source->packed_arguments_size;
    } else if (source->arguments_from_extra &&
               source->command.kernel.parameter_count) {
        free_node(clone);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    set_node_extra_options(clone);

    if (owner) {
        CUresult result = retain_owner ? retain_owner(owner)
                                       : CUDA_ERROR_INVALID_VALUE;
        if (result != CUDA_SUCCESS) {
            free_node(clone);
            return result;
        }
        clone->retained_owner = owner;
        clone->retain_owner = retain_owner;
        clone->release_owner = release_owner;
    }
    *out = clone;
    return CUDA_SUCCESS;
}

static CUresult retain_cloned_node_owner(const GraphNode *source, GraphNode *clone)
{
    if (!source->retained_owner && !source->retain_owner && !source->release_owner)
        return CUDA_SUCCESS;
    if (!source->retained_owner || !source->retain_owner || !source->release_owner)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = source->retain_owner(source->retained_owner);
    if (result != CUDA_SUCCESS)
        return result;
    clone->retained_owner = source->retained_owner;
    clone->retain_owner = source->retain_owner;
    clone->release_owner = source->release_owner;
    return CUDA_SUCCESS;
}

static CUresult clone_graph_node(const GraphNode *source, unsigned depth,
                                 GraphNode **out)
{
    if (!source || !out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;

    CUgraphNode handle = nvk_cuda_handle_token();
    if (!handle)
        return CUDA_ERROR_OUT_OF_MEMORY;

    if (source->type == CU_GRAPH_NODE_TYPE_KERNEL) {
        GraphNode *clone = NULL;
        CUresult result = clone_kernel_node(source, handle, NULL, NULL, NULL, &clone);
        if (result != CUDA_SUCCESS)
            return result;
        result = retain_cloned_node_owner(source, clone);
        if (result != CUDA_SUCCESS) {
            free_node(clone);
            return result;
        }
        clone->cloned_from = source->handle;
        *out = clone;
        return CUDA_SUCCESS;
    }

    GraphNode *clone = new_node(source->type);
    if (!clone)
        return CUDA_ERROR_OUT_OF_MEMORY;
    clone->handle = handle;
    clone->cloned_from = source->handle;
    switch (source->type) {
    case CU_GRAPH_NODE_TYPE_MEMCPY:
    case CU_GRAPH_NODE_TYPE_MEMSET:
        clone->command.memory = source->command.memory;
        break;
    case CU_GRAPH_NODE_TYPE_EMPTY:
        break;
    case CU_GRAPH_NODE_TYPE_GRAPH:
        if (!source->child_graph || depth >= CUDA_GRAPH_MAX_NESTING) {
            free_node(clone);
            return CUDA_ERROR_INVALID_VALUE;
        }
        {
            CUresult result = clone_graph_object(source->child_graph, true,
                                                 depth + 1, &clone->child_graph);
            if (result != CUDA_SUCCESS) {
                free_node(clone);
                return result;
            }
        }
        break;
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT:
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD:
        clone->command.event = source->command.event;
        break;
    case CU_GRAPH_NODE_TYPE_HOST:
        clone->command.host = source->command.host;
        break;
    case CU_GRAPH_NODE_TYPE_MEM_ALLOC:
    case CU_GRAPH_NODE_TYPE_MEM_FREE:
    default:
        free_node(clone);
        return CUDA_ERROR_INVALID_VALUE;
    }

    CUresult result = retain_cloned_node_owner(source, clone);
    if (result != CUDA_SUCCESS) {
        free_node(clone);
        return result;
    }
    *out = clone;
    return CUDA_SUCCESS;
}

static CUresult clone_graph_object(CUgraph original, bool embedded,
                                   unsigned depth, CUgraph *out)
{
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (!original || original->streams || original->invalidated ||
        original->memory_nodes || depth > CUDA_GRAPH_MAX_NESTING)
        return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < original->count; ++i)
        if (original->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_ALLOC ||
            original->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_FREE)
            return CUDA_ERROR_INVALID_VALUE;

    if (original->count > SIZE_MAX / sizeof(GraphNode *) ||
        original->edge_count > SIZE_MAX / sizeof(GraphEdge))
        return CUDA_ERROR_OUT_OF_MEMORY;

    CUgraph clone = new_graph(original->context);
    if (!clone)
        return CUDA_ERROR_OUT_OF_MEMORY;
    clone->embedded = embedded;
    clone->depth = depth;
    clone->owner_key = original->owner_key;
    CUresult result = nvk_user_object_set_clone(
        &clone->user_objects, &clone->user_object_count,
        &clone->user_object_capacity, original->user_objects,
        original->user_object_count);
    if (result != CUDA_SUCCESS) {
        delete_graph(clone);
        return result;
    }
    if (original->count) {
        clone->nodes = calloc(original->count, sizeof(*clone->nodes));
        if (!clone->nodes) {
            delete_graph(clone);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        clone->capacity = original->count;
    }
    if (original->edge_count) {
        clone->edges = malloc(original->edge_count * sizeof(*clone->edges));
        if (!clone->edges) {
            delete_graph(clone);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        memcpy(clone->edges, original->edges,
               original->edge_count * sizeof(*clone->edges));
        clone->edge_count = clone->edge_capacity = original->edge_count;
    }

    for (size_t i = 0; i < original->count; ++i) {
        GraphNode *node = NULL;
        result = clone_graph_node(original->nodes[i], depth, &node);
        if (result != CUDA_SUCCESS) {
            delete_graph(clone);
            return result;
        }
        clone->nodes[clone->count++] = node;
    }
    *out = clone;
    return CUDA_SUCCESS;
}

static void clear_graph_owner(GraphNode *node)
{
    if (!node || !node->release_owner)
        return;
    CudaGraphOwnerReleaseFn release = node->release_owner;
    void *owner = node->retained_owner;
    node->release_owner = NULL;
    node->retain_owner = NULL;
    node->retained_owner = NULL;
    release(owner);
}

CUresult cuGraphClone(CUgraph *out, CUgraph original_handle)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;

    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph original = find_graph(context, original_handle);
    if (!original)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph clone = NULL;
    result = clone_graph_object(original, false, 0, &clone);
    if (result != CUDA_SUCCESS)
        return result;
    *out = clone->handle;
    return CUDA_SUCCESS;
}

CUresult cuGraphNodeFindInClone(CUgraphNode *out, CUgraphNode original_node,
                                CUgraph cloned_handle)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (!original_node)
        return CUDA_ERROR_INVALID_VALUE;

    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph clone = find_graph(context, cloned_handle);
    if (!clone)
        return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < clone->count; ++i) {
        GraphNode *node = clone->nodes[i];
        if (node->cloned_from == original_node) {
            *out = node->handle;
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult nvk_cuda_graph_validate_replace(CUgraph target_handle,
                                         bool update_existing,
                                         const void *owner_key)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!owner_key)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph target = find_graph(context, target_handle);
    if (!target || target->streams)
        return CUDA_ERROR_INVALID_VALUE;
    if (target->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (update_existing) {
        if (!target->count || target->owner_key != owner_key ||
            target->memory_nodes)
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    } else if (target->count || target->edge_count || target->owner_key) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

CUresult nvk_cuda_graph_replace(CUgraph target_handle, CUgraph source_handle,
                                bool update_existing, const void *owner_key,
                                void *owner,
                                CudaGraphOwnerRetainFn retain_owner,
                                CudaGraphOwnerReleaseFn release_owner)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!owner_key || (owner && (!retain_owner || !release_owner)) ||
        (!owner && (retain_owner || release_owner)))
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph target = find_graph(context, target_handle);
    CUgraph source = find_graph(context, source_handle);
    if (!target || !source || target == source || target->streams ||
        source->streams)
        return CUDA_ERROR_INVALID_VALUE;
    if (target->invalidated || source->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (target->memory_nodes || source->memory_nodes || source->count == 0)
        return CUDA_ERROR_NOT_SUPPORTED;
    for (size_t i = 0; i < source->count; ++i)
        if (source->nodes[i]->type != CU_GRAPH_NODE_TYPE_KERNEL)
            return CUDA_ERROR_NOT_SUPPORTED;

    if (!update_existing) {
        if (target->count || target->edge_count || target->owner_key)
            return CUDA_ERROR_INVALID_VALUE;
        size_t retained = 0;
        if (owner) {
            for (; retained < source->count; ++retained) {
                result = retain_owner(owner);
                if (result != CUDA_SUCCESS)
                    break;
                source->nodes[retained]->retained_owner = owner;
                source->nodes[retained]->retain_owner = retain_owner;
                source->nodes[retained]->release_owner = release_owner;
            }
            if (result != CUDA_SUCCESS) {
                while (retained)
                    clear_graph_owner(source->nodes[--retained]);
                return result;
            }
        }
        target->nodes = source->nodes;
        target->count = source->count;
        target->capacity = source->capacity;
        target->edges = source->edges;
        target->edge_count = source->edge_count;
        target->edge_capacity = source->edge_capacity;
        target->memory_nodes = source->memory_nodes;
        target->owner_key = owner_key;
        source->nodes = NULL;
        source->count = 0;
        source->capacity = 0;
        source->edges = NULL;
        source->edge_count = 0;
        source->edge_capacity = 0;
        source->memory_nodes = false;
        return CUDA_SUCCESS;
    }

    if (!target->count || target->owner_key != owner_key ||
        target->count != source->count ||
        target->edge_count != source->edge_count ||
        target->memory_nodes)
        return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    for (size_t i = 0; i < target->edge_count; ++i) {
        const GraphEdge *old = &target->edges[i];
        const GraphEdge *next = &source->edges[i];
        if (old->from != next->from || old->to != next->to ||
            !same_edge_data(&old->data, &next->data))
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    }
    for (size_t i = 0; i < target->count; ++i) {
        if (!same_cudnn_kernel_shape(target->nodes[i], source->nodes[i]) ||
            !nvk_graph_kernel_live(source->nodes[i]->command.kernel.function,
                                   source->nodes[i]->command.kernel.identity))
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    }

    GraphNode **replacements = calloc(source->count, sizeof(*replacements));
    if (!replacements)
        return CUDA_ERROR_OUT_OF_MEMORY;
    for (size_t i = 0; i < source->count; ++i) {
        result = clone_kernel_node(source->nodes[i], target->nodes[i]->handle,
                                   owner, retain_owner, release_owner,
                                   &replacements[i]);
        if (result != CUDA_SUCCESS) {
            for (size_t j = 0; j < i; ++j)
                free_node(replacements[j]);
            free(replacements);
            return result;
        }
        replacements[i]->cloned_from = target->nodes[i]->cloned_from;
    }
    for (size_t i = 0; i < target->count; ++i) {
        GraphNode *old = target->nodes[i];
        target->nodes[i] = replacements[i];
        free_node(old);
    }
    free(replacements);
    return CUDA_SUCCESS;
}

CUresult cuGraphAddEmptyNode(CUgraphNode *out, CUgraph handle,
                             const CUgraphNode *dependencies, size_t count)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    GraphNode *node = new_node(CU_GRAPH_NODE_TYPE_EMPTY);
    if (!node)
        return CUDA_ERROR_OUT_OF_MEMORY;
    result = append_node(graph, node, dependencies, count);
    if (result != CUDA_SUCCESS) {
        free_node(node);
        return result;
    }
    *out = node->handle;
    return CUDA_SUCCESS;
}

CUresult cuGraphGetNodes(CUgraph handle, CUgraphNode *nodes, size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!count)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (nodes)
        for (size_t i = 0; i < *count; ++i)
            nodes[i] = i < graph->count ? graph->nodes[i]->handle : NULL;
    if (!nodes || *count > graph->count)
        *count = graph->count;
    return CUDA_SUCCESS;
}

CUresult cuGraphGetRootNodes(CUgraph handle, CUgraphNode *root_nodes,
                             size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!count)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;

    bool *has_dependencies = NULL;
    if (graph->count) {
        if (graph->count > SIZE_MAX / sizeof(*has_dependencies))
            return CUDA_ERROR_OUT_OF_MEMORY;
        has_dependencies = calloc(graph->count, sizeof(*has_dependencies));
        if (!has_dependencies)
            return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (size_t i = 0; i < graph->edge_count; ++i) {
        const size_t destination = graph->edges[i].to;
        if (destination >= graph->count) {
            free(has_dependencies);
            return CUDA_ERROR_INVALID_VALUE;
        }
        has_dependencies[destination] = true;
    }

    const size_t capacity = root_nodes ? *count : 0;
    size_t root_count = 0;
    size_t written = 0;
    for (size_t i = 0; i < graph->count; ++i) {
        if (has_dependencies[i])
            continue;
        if (root_nodes && written < capacity)
            root_nodes[written++] = graph->nodes[i]->handle;
        ++root_count;
    }
    if (root_nodes)
        for (size_t i = written; i < capacity; ++i)
            root_nodes[i] = NULL;
    *count = root_nodes && capacity < root_count ? capacity : root_count;
    free(has_dependencies);
    return CUDA_SUCCESS;
}

static GraphNode **find_node_slot(CUcontext context, CUgraphNode handle)
{
    for (CUgraph graph = graphs; graph; graph = graph->next) {
        if (graph->context != context)
            continue;
        size_t index = node_index(graph, handle);
        if (index != SIZE_MAX)
            return &graph->nodes[index];
    }
    return NULL;
}

static CUresult locate_graph_node(CUgraphNode handle, CUgraph *graph_out,
                                  size_t *index_out, GraphNode **node_out)
{
    if (!handle)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    for (CUgraph graph = graphs; graph; graph = graph->next) {
        if (graph->context != context)
            continue;
        size_t index = node_index(graph, handle);
        if (index == SIZE_MAX)
            continue;
        if (graph_out)
            *graph_out = graph;
        if (index_out)
            *index_out = index;
        if (node_out)
            *node_out = graph->nodes[index];
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static CUresult get_graph_node(CUgraphNode handle, GraphNode **out)
{
    return locate_graph_node(handle, NULL, NULL, out);
}

void nvkCudaGraphRuntimeFunctionScopeEnter(
    const void *token, NvkCudaGraphRuntimeFunctionKind kind,
    NvkCudaGraphRuntimeFunctionToken *previous)
{
    if (previous)
        *previous = runtime_function_token;
    runtime_function_token = (NvkCudaGraphRuntimeFunctionToken){
        .token = token,
        .kind = kind
    };
}

void nvkCudaGraphRuntimeFunctionScopeLeave(
    const NvkCudaGraphRuntimeFunctionToken *previous)
{
    runtime_function_token = previous ? *previous
        : (NvkCudaGraphRuntimeFunctionToken){0};
}

NvkCudaGraphRuntimeFunctionToken nvk_graph_runtime_function_token_current(void)
{
    return runtime_function_token;
}

CUresult nvkCudaGraphRuntimeNodeGetFunctionToken(
    CUgraphNode handle, NvkCudaGraphRuntimeFunctionToken *token)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!token)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node = NULL;
    CUresult result = get_graph_node(handle, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_KERNEL)
        return CUDA_ERROR_INVALID_VALUE;
    *token = (NvkCudaGraphRuntimeFunctionToken){
        .token = node->command.kernel.runtime_function_token,
        .kind = node->command.kernel.runtime_function_kind
    };
    return CUDA_SUCCESS;
}

static CUresult query_node_edges(CUgraphNode handle, bool dependents,
                                 CUgraphNode *nodes, CUgraphEdgeData *edge_data,
                                 size_t *count, bool report_lossy)
{
    if (!count || (edge_data && !nodes))
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph graph;
    size_t node_index_value;
    CUresult result = locate_graph_node(handle, &graph, &node_index_value, NULL);
    if (result != CUDA_SUCCESS)
        return result;

    size_t actual = 0;
    for (size_t i = 0; i < graph->edge_count; ++i) {
        const GraphEdge *edge = &graph->edges[i];
        if ((dependents ? edge->from : edge->to) == node_index_value)
            ++actual;
    }
    if (!nodes) {
        *count = actual;
        return CUDA_SUCCESS;
    }

    const size_t capacity = *count;
    const size_t returned = capacity < actual ? capacity : actual;
    if (!edge_data && report_lossy) {
        size_t seen = 0;
        for (size_t i = 0; i < graph->edge_count && seen < returned; ++i) {
            const GraphEdge *edge = &graph->edges[i];
            if ((dependents ? edge->from : edge->to) != node_index_value)
                continue;
            if (!same_edge_data(&edge->data, &(CUgraphEdgeData){0}))
                return CUDA_ERROR_LOSSY_QUERY;
            ++seen;
        }
    }
    size_t written = 0;
    for (size_t i = 0; i < graph->edge_count; ++i) {
        const GraphEdge *edge = &graph->edges[i];
        if ((dependents ? edge->from : edge->to) != node_index_value)
            continue;
        if (written == returned)
            break;
        const size_t neighbor = dependents ? edge->to : edge->from;
        nodes[written] = graph->nodes[neighbor]->handle;
        if (edge_data)
            edge_data[written] = edge->data;
        ++written;
    }
    for (size_t i = returned; i < capacity; ++i) {
        nodes[i] = NULL;
        if (edge_data)
            edge_data[i] = (CUgraphEdgeData){0};
    }
    *count = returned;
    return CUDA_SUCCESS;
}

CUresult cuGraphNodeGetDependencies(CUgraphNode handle, CUgraphNode *dependencies,
                                    size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    return query_node_edges(handle, false, dependencies, NULL, count, false);
}

CUresult cuGraphNodeGetDependencies_v2(CUgraphNode handle, CUgraphNode *dependencies,
                                       CUgraphEdgeData *edge_data, size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    return query_node_edges(handle, false, dependencies, edge_data, count, true);
}

CUresult cuGraphNodeGetDependentNodes(CUgraphNode handle, CUgraphNode *dependents,
                                      size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    return query_node_edges(handle, true, dependents, NULL, count, false);
}

CUresult cuGraphNodeGetDependentNodes_v2(CUgraphNode handle, CUgraphNode *dependents,
                                         CUgraphEdgeData *edge_data, size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    return query_node_edges(handle, true, dependents, edge_data, count, true);
}

static CUresult graph_get_edges(CUgraph handle, CUgraphNode *from, CUgraphNode *to,
                                CUgraphEdgeData *edge_data, size_t *count,
                                bool report_lossy)
{
    if (!count || (!from != !to) || (edge_data && !from))
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (!from) {
        *count = graph->edge_count;
        return CUDA_SUCCESS;
    }

    const size_t capacity = *count;
    const size_t returned = capacity < graph->edge_count ? capacity : graph->edge_count;
    if (!edge_data && report_lossy)
        for (size_t i = 0; i < returned; ++i)
            if (!same_edge_data(&graph->edges[i].data, &(CUgraphEdgeData){0}))
                return CUDA_ERROR_LOSSY_QUERY;
    for (size_t i = 0; i < returned; ++i) {
        from[i] = graph->nodes[graph->edges[i].from]->handle;
        to[i] = graph->nodes[graph->edges[i].to]->handle;
        if (edge_data)
            edge_data[i] = graph->edges[i].data;
    }
    for (size_t i = returned; i < capacity; ++i) {
        from[i] = to[i] = NULL;
        if (edge_data)
            edge_data[i] = (CUgraphEdgeData){0};
    }
    *count = returned;
    return CUDA_SUCCESS;
}

CUresult cuGraphGetEdges_v2(CUgraph handle, CUgraphNode *from, CUgraphNode *to,
                            CUgraphEdgeData *edge_data, size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    return graph_get_edges(handle, from, to, edge_data, count, true);
}

CUresult cuGraphGetEdges(CUgraph handle, CUgraphNode *from, CUgraphNode *to, size_t *count)
{
    NVK_CUDA_DRIVER_GUARD();
    return graph_get_edges(handle, from, to, NULL, count, false);
}

static CUresult graph_add_dependencies(CUgraph handle, const CUgraphNode *from,
                                       const CUgraphNode *to,
                                       const CUgraphEdgeData *edge_data,
                                       size_t count)
{
    if (count && (!from || !to))
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (!count)
        return CUDA_SUCCESS;
    if (count > SIZE_MAX - graph->edge_count ||
        graph->edge_count + count > SIZE_MAX / sizeof(GraphEdge))
        return CUDA_ERROR_OUT_OF_MEMORY;
    const size_t total = graph->edge_count + count;
    GraphEdge *candidate = malloc(total * sizeof(*candidate));
    if (!candidate)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (graph->edge_count)
        memcpy(candidate, graph->edges, graph->edge_count * sizeof(*candidate));
    size_t added = graph->edge_count;
    for (size_t i = 0; i < count; ++i) {
        const size_t source = node_index(graph, from[i]);
        const size_t dependent = node_index(graph, to[i]);
        if (source == SIZE_MAX || dependent == SIZE_MAX ||
            find_edge(candidate, added, source, dependent, NULL) != SIZE_MAX) {
            free(candidate);
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (!valid_edge_data(graph, source, dependent,
                             edge_data ? &edge_data[i] : NULL)) {
            free(candidate);
            return CUDA_ERROR_INVALID_VALUE;
        }
        candidate[added++] = (GraphEdge){
            .from = source,
            .to = dependent,
            .data = edge_data ? edge_data[i] : (CUgraphEdgeData){0}
        };
    }
    size_t *order = NULL;
    result = graph_topological_order(graph->count, candidate, total, &order);
    free(order);
    if (result != CUDA_SUCCESS) {
        free(candidate);
        return result;
    }
    free(graph->edges);
    graph->edges = candidate;
    graph->edge_count = graph->edge_capacity = total;
    return CUDA_SUCCESS;
}

CUresult cuGraphAddDependencies(CUgraph handle, const CUgraphNode *from,
                                const CUgraphNode *to, size_t count)
{
    NVK_CUDA_DRIVER_GUARD();
    return graph_add_dependencies(handle, from, to, NULL, count);
}

CUresult cuGraphAddDependencies_v2(CUgraph handle, const CUgraphNode *from,
                                   const CUgraphNode *to,
                                   const CUgraphEdgeData *edge_data, size_t count)
{
    NVK_CUDA_DRIVER_GUARD();
    return graph_add_dependencies(handle, from, to, edge_data, count);
}

static CUresult graph_remove_dependencies(CUgraph handle, const CUgraphNode *from,
                                          const CUgraphNode *to,
                                          const CUgraphEdgeData *edge_data,
                                          size_t count)
{
    if (count && (!from || !to))
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (!count)
        return CUDA_SUCCESS;
    if (graph->memory_nodes || graph->edge_count > SIZE_MAX / sizeof(GraphEdge))
        return CUDA_ERROR_INVALID_VALUE;

    bool *remove = calloc(graph->edge_count, sizeof(*remove));
    GraphEdge *candidate = graph->edge_count
        ? malloc(graph->edge_count * sizeof(*candidate)) : NULL;
    if (graph->edge_count && (!remove || !candidate)) {
        free(remove);
        free(candidate);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (graph->edge_count)
        memcpy(candidate, graph->edges, graph->edge_count * sizeof(*candidate));
    for (size_t i = 0; i < count; ++i) {
        const size_t source = node_index(graph, from[i]);
        const size_t dependent = node_index(graph, to[i]);
        const CUgraphEdgeData zero = {0};
        const CUgraphEdgeData *data = edge_data ? &edge_data[i] : &zero;
        const size_t edge = source == SIZE_MAX || dependent == SIZE_MAX
            ? SIZE_MAX : find_edge(candidate, graph->edge_count, source, dependent, data);
        if (edge == SIZE_MAX || remove[edge]) {
            free(remove);
            free(candidate);
            return CUDA_ERROR_INVALID_VALUE;
        }
        remove[edge] = true;
    }
    size_t kept = 0;
    for (size_t i = 0; i < graph->edge_count; ++i)
        if (!remove[i])
            candidate[kept++] = candidate[i];
    free(remove);
    free(graph->edges);
    graph->edges = candidate;
    graph->edge_count = kept;
    graph->edge_capacity = graph->edge_count;
    return CUDA_SUCCESS;
}

CUresult cuGraphRemoveDependencies(CUgraph handle, const CUgraphNode *from,
                                   const CUgraphNode *to, size_t count)
{
    NVK_CUDA_DRIVER_GUARD();
    return graph_remove_dependencies(handle, from, to, NULL, count);
}

CUresult cuGraphRemoveDependencies_v2(CUgraph handle, const CUgraphNode *from,
                                      const CUgraphNode *to,
                                      const CUgraphEdgeData *edge_data, size_t count)
{
    NVK_CUDA_DRIVER_GUARD();
    return graph_remove_dependencies(handle, from, to, edge_data, count);
}

static CUresult add_event_node(CUgraphNode *out, CUgraph graph_handle,
                               const CUgraphNode *dependencies, size_t count,
                               CUevent event, CUgraphNodeType type)
{
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, graph_handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (nvk_graph_validate_event(event, type == CU_GRAPH_NODE_TYPE_WAIT_EVENT) != CUDA_SUCCESS)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node = new_event_node(type, event);
    if (!node)
        return CUDA_ERROR_OUT_OF_MEMORY;
    result = append_node(graph, node, dependencies, count);
    if (result == CUDA_SUCCESS)
        *out = node->handle;
    else
        free_node(node);
    return result;
}

static CUresult get_node_event(CUgraphNode handle, CUgraphNodeType type, CUevent *out)
{
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node;
    CUresult result = get_graph_node(handle, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != type)
        return CUDA_ERROR_INVALID_VALUE;
    *out = node->command.event;
    return CUDA_SUCCESS;
}

static CUresult replace_node_event(GraphNode **slot, CUevent event)
{
    GraphNode *original = *slot;
    if (original->command.event == event)
        return CUDA_SUCCESS;
    if (original->references == 1) {
        original->command.event = event;
        return CUDA_SUCCESS;
    }

    /* Graphs and executables share immutable nodes until either is edited. */
    GraphNode *copy = new_event_node(original->type, event);
    if (!copy)
        return CUDA_ERROR_OUT_OF_MEMORY;
    copy->handle = original->handle;
    copy->cloned_from = original->cloned_from;
    *slot = copy;
    free_node(original);
    return CUDA_SUCCESS;
}

static CUresult set_node_event(CUgraphExec exec_handle, CUgraphNode handle,
                               CUgraphNodeType type, CUevent event)
{
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    GraphNode **slot;
    if (exec_handle) {
        CUgraphExec exec = find_exec(context, exec_handle);
        CUgraph source = exec ? find_graph(context, exec->source_graph) : NULL;
        size_t index = source ? node_index(source, handle) : SIZE_MAX;
        if (index == SIZE_MAX || source->nodes[index]->type != type)
            return CUDA_ERROR_INVALID_VALUE;
        size_t exec_index = SIZE_MAX;
        for (size_t i = 0; i < exec->count; ++i)
            if (exec->nodes[i]->handle == handle) {
                exec_index = i;
                break;
            }
        if (exec_index == SIZE_MAX)
            return CUDA_ERROR_INVALID_VALUE;
        /* The executable keeps its instantiation-time node order when the
         * source graph is edited. Resolve the original node handle in both
         * snapshots instead of reusing the source graph's current index. */
        slot = &exec->nodes[exec_index];
    } else {
        slot = find_node_slot(context, handle);
    }
    if (!slot || (*slot)->type != type ||
        nvk_graph_validate_event(event, type == CU_GRAPH_NODE_TYPE_WAIT_EVENT) != CUDA_SUCCESS)
        return CUDA_ERROR_INVALID_VALUE;
    /* Graph replay calls cuEventRecord/cuStreamWaitEvent synchronously while
     * enqueuing. Those calls snapshot submission serials; pending timestamps
     * are retained by their submissions, so this edit affects later launches
     * without keeping the previous event object alive for queued work. */
    return replace_node_event(slot, event);
}

CUresult cuGraphAddEventRecordNode(CUgraphNode *out, CUgraph graph,
                                   const CUgraphNode *dependencies, size_t count, CUevent event)
{
    NVK_CUDA_DRIVER_GUARD();
    return add_event_node(out, graph, dependencies, count, event, CU_GRAPH_NODE_TYPE_EVENT_RECORD);
}

CUresult cuGraphEventRecordNodeGetEvent(CUgraphNode node, CUevent *event)
{
    NVK_CUDA_DRIVER_GUARD();
    return get_node_event(node, CU_GRAPH_NODE_TYPE_EVENT_RECORD, event);
}

CUresult cuGraphEventRecordNodeSetEvent(CUgraphNode node, CUevent event)
{
    NVK_CUDA_DRIVER_GUARD();
    return set_node_event(NULL, node, CU_GRAPH_NODE_TYPE_EVENT_RECORD, event);
}

CUresult cuGraphExecEventRecordNodeSetEvent(CUgraphExec exec, CUgraphNode node, CUevent event)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!exec)
        return CUDA_ERROR_INVALID_VALUE;
    return set_node_event(exec, node, CU_GRAPH_NODE_TYPE_EVENT_RECORD, event);
}

CUresult cuGraphAddEventWaitNode(CUgraphNode *out, CUgraph graph,
                                   const CUgraphNode *dependencies, size_t count, CUevent event)
{
    NVK_CUDA_DRIVER_GUARD();
    return add_event_node(out, graph, dependencies, count, event, CU_GRAPH_NODE_TYPE_WAIT_EVENT);
}

CUresult cuGraphEventWaitNodeGetEvent(CUgraphNode node, CUevent *event)
{
    NVK_CUDA_DRIVER_GUARD();
    return get_node_event(node, CU_GRAPH_NODE_TYPE_WAIT_EVENT, event);
}

CUresult cuGraphEventWaitNodeSetEvent(CUgraphNode node, CUevent event)
{
    NVK_CUDA_DRIVER_GUARD();
    return set_node_event(NULL, node, CU_GRAPH_NODE_TYPE_WAIT_EVENT, event);
}

CUresult cuGraphExecEventWaitNodeSetEvent(CUgraphExec exec, CUgraphNode node, CUevent event)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!exec)
        return CUDA_ERROR_INVALID_VALUE;
    return set_node_event(exec, node, CU_GRAPH_NODE_TYPE_WAIT_EVENT, event);
}

CUresult cuGraphNodeGetType(CUgraphNode handle, CUgraphNodeType *type)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!type)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node;
    CUresult result = get_graph_node(handle, &node);
    if (result == CUDA_SUCCESS)
        *type = node->type;
    return result;
}

static CUresult find_graph_for_memory_node(CUgraph handle, CUgraph *out)
{
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->embedded)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    *out = graph;
    return CUDA_SUCCESS;
}

static CUresult prepare_graph_memset_memory(
    const CUDA_MEMSET_NODE_PARAMS *params, CUgraph owner,
    CudaGraphMemory *memory)
{
    size_t width_bytes = 0;
    CudaGraphFillAllocationKind kind;
    CUresult result = nvk_graph_validate_memset_destination(
        params, owner, &width_bytes, &kind);
    if (result != CUDA_SUCCESS)
        return result;
    *memory = (CudaGraphMemory){
        .operation = GRAPH_FILL,
        .destination = params->dst,
        .bytes = width_bytes,
        .pitch = params->pitch,
        .height = params->height,
        .depth = 1,
        .fill_pattern = nvk_graph_memset_pattern(params->value,
                                                  params->elementSize),
        .element_size = params->elementSize,
        .fill_allocation_kind = kind
    };
    return CUDA_SUCCESS;
}

CUresult cuGraphAddMemsetNode(CUgraphNode *out, CUgraph handle,
                              const CUgraphNode *dependencies, size_t count,
                              const CUDA_MEMSET_NODE_PARAMS *candidate,
                              CUcontext requested_context)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out || !candidate)
        return CUDA_ERROR_INVALID_VALUE;
    CUDA_MEMSET_NODE_PARAMS params;
    memcpy(&params, candidate, sizeof(params));

    CUcontext context = NULL;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    if (requested_context != graph->context)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    CudaGraphMemory memory;
    result = prepare_graph_memset_memory(&params, graph->handle, &memory);
    if (result != CUDA_SUCCESS)
        return result;

    GraphNode *node = new_node(CU_GRAPH_NODE_TYPE_MEMSET);
    if (!node)
        return CUDA_ERROR_OUT_OF_MEMORY;
    node->command.memory = memory;
    result = append_node(graph, node, dependencies, count);
    if (result != CUDA_SUCCESS) {
        free_node(node);
        return result;
    }
    *out = node->handle;
    return CUDA_SUCCESS;
}

static CUresult replace_memset_node(GraphNode **slot,
                                   const CudaGraphMemory *memory)
{
    GraphNode *original = *slot;
    if (original->references == 1) {
        original->command.memory = *memory;
        return CUDA_SUCCESS;
    }

    /* Replays share the initial node until either graph is edited. Keep
     * its handle and provenance so edges and executable indices stay valid. */
    GraphNode *replacement = NULL;
    CUresult result = clone_graph_node(original, 0, &replacement);
    if (result != CUDA_SUCCESS)
        return result;
    replacement->handle = original->handle;
    replacement->cloned_from = original->cloned_from;
    replacement->command.memory = *memory;
    *slot = replacement;
    free_node(original);
    return CUDA_SUCCESS;
}

CUresult cuGraphMemsetNodeSetParams(
    CUgraphNode handle, const CUDA_MEMSET_NODE_PARAMS *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph graph = NULL;
    GraphNode *node = NULL;
    size_t index = 0;
    CUresult result = locate_graph_node(handle, &graph, &index, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_MEMSET)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->streams)
        return CUDA_ERROR_ILLEGAL_STATE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;

    CudaGraphMemory memory;
    result = prepare_graph_memset_memory(params, graph->handle, &memory);
    if (result != CUDA_SUCCESS)
        return result;
    return replace_memset_node(&graph->nodes[index], &memory);
}

CUresult cuGraphAddMemAllocNode(CUgraphNode *out, CUgraph handle,
                                const CUgraphNode *depends, size_t count,
                                CUDA_MEM_ALLOC_NODE_PARAMS *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph graph;
    CUresult result = find_graph_for_memory_node(handle, &graph);
    if (result != CUDA_SUCCESS)
        return result;
    GraphNode *node;
    result = create_alloc_node(graph, params, &node);
    if (result != CUDA_SUCCESS)
        return result;
    result = append_node(graph, node, depends, count);
    if (result != CUDA_SUCCESS) {
        free_node(node);
        return result;
    }
    params->dptr = node->command.allocation.params.dptr;
    *out = node->handle;
    return CUDA_SUCCESS;
}

CUresult cuGraphAddMemFreeNode(CUgraphNode *out, CUgraph handle,
                               const CUgraphNode *depends, size_t count,
                               CUdeviceptr address)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph graph;
    CUresult result = find_graph_for_memory_node(handle, &graph);
    if (result != CUDA_SUCCESS)
        return result;
    GraphNode *node;
    result = create_free_node(graph, address, false, &node);
    if (result != CUDA_SUCCESS)
        return result;
    result = append_node(graph, node, depends, count);
    if (result != CUDA_SUCCESS) {
        free_node(node);
        return result;
    }
    if (graph->streams)
        nvk_graph_end_allocation_capture(node->allocation);
    *out = node->handle;
    return CUDA_SUCCESS;
}

CUresult cuGraphMemAllocNodeGetParams(CUgraphNode handle, CUDA_MEM_ALLOC_NODE_PARAMS *out)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node;
    CUresult result = get_graph_node(handle, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_MEM_ALLOC)
        return CUDA_ERROR_INVALID_VALUE;
    *out = node->command.allocation.params;
    return CUDA_SUCCESS;
}

CUresult cuGraphMemFreeNodeGetParams(CUgraphNode handle, CUdeviceptr *out)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node;
    CUresult result = get_graph_node(handle, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_MEM_FREE)
        return CUDA_ERROR_INVALID_VALUE;
    *out = node->command.free_address;
    return CUDA_SUCCESS;
}

CUresult cuGraphMemsetNodeGetParams(CUgraphNode handle,
                                    CUDA_MEMSET_NODE_PARAMS *out)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    GraphNode *node;
    CUresult result = get_graph_node(handle, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_MEMSET ||
        node->command.memory.operation != GRAPH_FILL)
        return CUDA_ERROR_INVALID_VALUE;

    const CudaGraphMemory *memory = &node->command.memory;
    /* CUDA_MEMSET_NODE_PARAMS only describes a 2D layout. The internal NVK
     * capture record can retain depth and slice pitch for 3D replay, but
     * flattening that shape here would return parameters that do not describe
     * the captured operation. */
    if (memory->depth > 1)
        return CUDA_ERROR_NOT_SUPPORTED;
    const size_t element_size = memory->element_size;
    if ((element_size != 1 && element_size != 2 && element_size != 4) ||
        memory->bytes % element_size != 0)
        return CUDA_ERROR_INVALID_VALUE;
    const uint32_t mask = UINT32_MAX >> (32 - 8 * element_size);

    CUDA_MEMSET_NODE_PARAMS params = {
        .dst = memory->destination,
        .pitch = memory->pitch,
        .value = memory->fill_pattern & mask,
        .elementSize = (unsigned int)element_size,
        .width = memory->bytes / element_size,
        .height = memory->height
    };
    *out = params;
    return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeGetAttribute(CUgraphNode node, CUkernelNodeAttrID attribute,
                                       CUkernelNodeAttrValue *value)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraphNodeType type;
    CUresult result = cuGraphNodeGetType(node, &type);
    if (result != CUDA_SUCCESS)
        return result == CUDA_ERROR_INVALID_VALUE ? CUDA_ERROR_INVALID_HANDLE : result;
    if (type != CU_GRAPH_NODE_TYPE_KERNEL)
        return CUDA_ERROR_INVALID_VALUE;

    /* The recorder accepts ordinary launches on priority-zero streams.
     * Ampere graph nodes have no configured cluster dimensions. */
    switch (attribute) {
    case CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION:
    case CU_KERNEL_NODE_ATTRIBUTE_COOPERATIVE:
    case CU_KERNEL_NODE_ATTRIBUTE_PRIORITY:
        *value = (CUkernelNodeAttrValue){0};
        return CUDA_SUCCESS;
    default:
        return CUDA_ERROR_NOT_SUPPORTED;
    }
}

static CUresult build_exec_snapshot(CUgraph graph, unsigned long long flags,
                                    bool register_exec, bool top_level,
                                    unsigned depth, CUgraphExec *out)
{
    if (!out || !graph || depth > CUDA_GRAPH_MAX_NESTING)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (flags & ~CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (graph->invalidated)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->streams)
        return CUDA_ERROR_ILLEGAL_STATE;
    if (graph->memory_nodes && !top_level)
        return CUDA_ERROR_INVALID_VALUE;
    if (top_level && graph->memory_nodes)
        for (CUgraphExec exec = executables; exec; exec = exec->next)
            if (exec->source_graph == graph->handle)
                return CUDA_ERROR_NOT_SUPPORTED;
    if (has_annotated_edges(graph->edges, graph->edge_count))
        return CUDA_ERROR_NOT_SUPPORTED;
    size_t *order = NULL;
    CUresult result = graph_topological_order(graph->count, graph->edges,
                                             graph->edge_count, &order);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = calloc(1, sizeof(*exec));
    if (!exec) {
        free(order);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    exec->handle = register_exec ? nvk_cuda_handle_token() : NULL;
    if (graph->count) {
        exec->nodes = calloc(graph->count, sizeof(*exec->nodes));
        exec->children = calloc(graph->count, sizeof(*exec->children));
        exec->source_nodes = calloc(graph->count, sizeof(*exec->source_nodes));
        exec->source_node_present = calloc(graph->count,
                                           sizeof(*exec->source_node_present));
        exec->node_enabled = calloc(graph->count, sizeof(*exec->node_enabled));
    }
    if (graph->edge_count)
        exec->edges = malloc(graph->edge_count * sizeof(*exec->edges));
    if ((register_exec && !exec->handle) ||
        (graph->count && (!exec->nodes || !exec->children || !exec->source_nodes ||
                          !exec->source_node_present || !exec->node_enabled)) ||
        (graph->edge_count && !exec->edges)) {
        free(exec->nodes);
        free(exec->children);
        free(exec->source_nodes);
        free(exec->source_node_present);
        free(exec->node_enabled);
        free(exec->edges);
        free(order);
        free(exec);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (graph->edge_count)
        memcpy(exec->edges, graph->edges, graph->edge_count * sizeof(*exec->edges));
    exec->order = order;
    result = nvk_user_object_set_clone(
        &exec->user_objects, &exec->user_object_count,
        &exec->user_object_capacity, graph->user_objects,
        graph->user_object_count);
    if (result != CUDA_SUCCESS) {
        delete_exec_object(exec);
        return result;
    }
    for (size_t i = 0; i < graph->count; ++i) {
        exec->nodes[i] = graph->nodes[i];
        exec->nodes[i]->references++;
        exec->source_nodes[i] = exec->nodes[i]->handle;
        exec->source_node_present[i] = true;
        exec->node_enabled[i] = true;
    }
    exec->count = graph->count;
    exec->edge_count = graph->edge_count;
    exec->context = graph->context;
    exec->source_graph = graph->handle;
    exec->memory_nodes = graph->memory_nodes;
    exec->auto_free = (flags & CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH) != 0;
    for (size_t i = 0; i < graph->count; ++i) {
        if (exec->nodes[i]->type != CU_GRAPH_NODE_TYPE_GRAPH)
            continue;
        if (!exec->nodes[i]->child_graph) {
            delete_exec_object(exec);
            return CUDA_ERROR_INVALID_VALUE;
        }
        result = build_exec_snapshot(exec->nodes[i]->child_graph, 0, false,
                                     false, depth + 1, &exec->children[i]);
        if (result != CUDA_SUCCESS) {
            delete_exec_object(exec);
            return result;
        }
    }
    if (register_exec) {
        exec->registered = true;
        exec->next = executables;
        executables = exec;
    }
    *out = exec;
    return CUDA_SUCCESS;
}

CUresult cuGraphInstantiateWithFlags(CUgraphExec *out, CUgraph handle, unsigned long long flags)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraphExec exec = NULL;
    result = build_exec_snapshot(graph, flags, true, true, 0, &exec);
    if (result != CUDA_SUCCESS)
        return result;
    *out = exec->handle;
    return CUDA_SUCCESS;
}

static size_t exec_source_node_index(CUgraphExec exec, CUgraphNode handle)
{
    if (!exec || !handle || !exec->source_nodes || !exec->source_node_present)
        return SIZE_MAX;
    for (size_t i = 0; i < exec->count; ++i)
        if (exec->source_nodes[i] == handle && exec->source_node_present[i])
            return i;
    return SIZE_MAX;
}

CUresult cuGraphExecHostNodeSetParams(CUgraphExec handle, CUgraphNode node,
                                       const CUDA_HOST_NODE_PARAMS *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params || !params->fn)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, handle);
    size_t index = exec_source_node_index(exec, node);
    if (index == SIZE_MAX || !find_graph(context, exec->source_graph) ||
        exec->nodes[index]->type != CU_GRAPH_NODE_TYPE_HOST)
        return CUDA_ERROR_INVALID_VALUE;
    /* The backend snapshots callback and argument when the graph is enqueued. */
    return replace_host_node(&exec->nodes[index], params);
}

static bool graph_node_enable_supported(CUgraphNodeType type)
{
    return type == CU_GRAPH_NODE_TYPE_KERNEL ||
           type == CU_GRAPH_NODE_TYPE_MEMSET ||
           type == CU_GRAPH_NODE_TYPE_MEMCPY;
}

CUresult cuGraphExecMemsetNodeSetParams(
    CUgraphExec exec_handle, CUgraphNode node_handle,
    const CUDA_MEMSET_NODE_PARAMS *params, CUcontext requested_context)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context = NULL;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, exec_handle);
    CUgraph source = exec ? find_graph(context, exec->source_graph) : NULL;
    if (!source || requested_context != context)
        return CUDA_ERROR_INVALID_VALUE;

    const size_t source_index = node_index(source, node_handle);
    const size_t exec_index = exec_source_node_index(exec, node_handle);
    if (source_index == SIZE_MAX || exec_index == SIZE_MAX ||
        source->nodes[source_index]->type != CU_GRAPH_NODE_TYPE_MEMSET ||
        exec->nodes[exec_index]->type != CU_GRAPH_NODE_TYPE_MEMSET)
        return CUDA_ERROR_INVALID_VALUE;

    const CudaGraphMemory *original = &exec->nodes[exec_index]->command.memory;
    if (original->depth != 1 || params->height != original->height)
        return CUDA_ERROR_INVALID_VALUE;
    CudaGraphMemory memory;
    result = prepare_graph_memset_memory(params, source->handle, &memory);
    if (result != CUDA_SUCCESS)
        return result;
    if (memory.fill_allocation_kind != original->fill_allocation_kind)
        return CUDA_ERROR_INVALID_VALUE;
    if (original->height > 1 &&
        (memory.bytes != original->bytes || memory.pitch != original->pitch ||
         memory.element_size != original->element_size))
        return CUDA_ERROR_INVALID_VALUE;

    /* Vulkan records one-dimensional fills using the updated range at
     * launch. There is no instantiation-time scratch tied to their width. */
    return replace_memset_node(&exec->nodes[exec_index], &memory);
}

CUresult cuGraphNodeSetEnabled(CUgraphExec exec_handle, CUgraphNode node_handle,
                               unsigned int is_enabled)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, exec_handle);
    if (!exec || exec->context != context)
        return CUDA_ERROR_INVALID_VALUE;
    const size_t index = exec_source_node_index(exec, node_handle);
    if (index == SIZE_MAX || !graph_node_enable_supported(exec->nodes[index]->type))
        return CUDA_ERROR_INVALID_VALUE;
    exec->node_enabled[index] = is_enabled != 0;
    return CUDA_SUCCESS;
}

CUresult cuGraphNodeGetEnabled(CUgraphExec exec_handle, CUgraphNode node_handle,
                               unsigned int *is_enabled)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!is_enabled)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, exec_handle);
    if (!exec || exec->context != context)
        return CUDA_ERROR_INVALID_VALUE;
    const size_t index = exec_source_node_index(exec, node_handle);
    if (index == SIZE_MAX || !graph_node_enable_supported(exec->nodes[index]->type))
        return CUDA_ERROR_INVALID_VALUE;
    *is_enabled = exec->node_enabled[index] ? 1u : 0u;
    return CUDA_SUCCESS;
}

CudaGraphReplayPhase nvk_graph_replay_phase(void)
{
    return replay_phase;
}

static CUresult replay_node(const GraphNode *node, CUstream stream, bool auto_free)
{
    if (node->type == CU_GRAPH_NODE_TYPE_HOST)
        return cuLaunchHostFunc(stream, node->command.host.fn, node->command.host.userData);
    if (event_node_type(node->type)) {
        const bool wait = node->type == CU_GRAPH_NODE_TYPE_WAIT_EVENT;
        CUevent event = node->command.event;
        if (replay_phase == GRAPH_REPLAY_VALIDATE) {
            CUgraph capturing = NULL;
            if (find_captured_event(NULL, event, &capturing))
                return CUDA_ERROR_CAPTURED_EVENT;
            return nvk_graph_validate_event(event, wait);
        }
        return wait ? cuStreamWaitEvent(stream, event, CU_EVENT_WAIT_DEFAULT)
                    : cuEventRecord(event, stream);
    }
    if (node->type == CU_GRAPH_NODE_TYPE_MEM_ALLOC)
        return nvk_graph_allocate_on_launch(node->allocation, stream, auto_free);
    if (node->type == CU_GRAPH_NODE_TYPE_MEM_FREE)
        return nvk_graph_free_on_launch(node->allocation, stream);
    if (node->type == CU_GRAPH_NODE_TYPE_KERNEL) {
        const CudaGraphKernel *k = &node->command.kernel;
        if (replay_phase == GRAPH_REPLAY_VALIDATE && !nvk_graph_kernel_live(k->function, k->identity))
            return CUDA_ERROR_INVALID_HANDLE;
        return cuLaunchKernel(k->function, k->grid[0], k->grid[1], k->grid[2],
                              k->block[0], k->block[1], k->block[2], k->shared,
                              stream, node->arguments, NULL);
    }
    if (node->type == CU_GRAPH_NODE_TYPE_GRAPH)
        return CUDA_ERROR_INVALID_VALUE;
    const CudaGraphMemory *m = &node->command.memory;
    switch (m->operation) {
    case GRAPH_EMPTY:
        return CUDA_SUCCESS;
    case GRAPH_COPY_H_TO_D:
        return cuMemcpyHtoDAsync_v2(m->destination, m->host_source, m->bytes, stream);
    case GRAPH_COPY_D_TO_H:
        return cuMemcpyDtoHAsync_v2(m->host_destination, m->source, m->bytes, stream);
    case GRAPH_COPY_D_TO_D:
        return cuMemcpyDtoDAsync_v2(m->destination, m->source, m->bytes, stream);
    case GRAPH_FILL:
        if ((m->element_size != 1 && m->element_size != 2 &&
             m->element_size != 4) || m->bytes % m->element_size != 0)
            return CUDA_ERROR_INVALID_VALUE;
        return nvkCuMemsetPitchedPattern(m->destination, m->fill_pattern,
                                         m->element_size,
                                         m->bytes / m->element_size, m->height,
                                         m->depth, m->pitch, m->slice_pitch,
                                         stream, 0);
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static CUresult replay_exec_snapshot(CUgraphExec exec, CUstream stream)
{
    if (!exec)
        return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < exec->count; ++i) {
        const size_t index = exec->order[i];
        if (exec->node_enabled && !exec->node_enabled[index])
            continue;
        /* Publish the serial before an event, copy, callback or allocation
         * can observe the graph's completion so far. */
        if (replay_phase == GRAPH_REPLAY_ENQUEUE &&
            exec->nodes[index]->type != CU_GRAPH_NODE_TYPE_KERNEL) {
            CUresult result = nvk_graph_flush_launches(exec->context);
            if (result != CUDA_SUCCESS)
                return result;
        }
        CUresult result;
        if (exec->children && exec->children[index])
            result = replay_exec_snapshot(exec->children[index], stream);
        else
            result = replay_node(exec->nodes[index], stream, exec->auto_free);
        if (result != CUDA_SUCCESS)
            return result;
    }
    return CUDA_SUCCESS;
}

static CUresult collect_exec_user_objects(CUgraphExec exec,
                                          CudaGraphUserObjectRef **refs,
                                          size_t *count, size_t *capacity,
                                          unsigned depth)
{
    if (!exec || depth > CUDA_GRAPH_MAX_NESTING)
        return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < exec->user_object_count; ++i) {
        CUresult result = nvk_user_object_set_add(
            refs, count, capacity, exec->user_objects[i].object,
            exec->user_objects[i].count, false);
        if (result != CUDA_SUCCESS)
            return result;
    }
    if (exec->children)
        for (size_t i = 0; i < exec->count; ++i)
            if (exec->children[i]) {
                CUresult result = collect_exec_user_objects(
                    exec->children[i], refs, count, capacity, depth + 1);
                if (result != CUDA_SUCCESS)
                    return result;
            }
    return CUDA_SUCCESS;
}

static void release_exec_user_objects(CUgraphExec exec, unsigned depth)
{
    if (!exec || depth > CUDA_GRAPH_MAX_NESTING)
        return;
    if (exec->children)
        for (size_t i = 0; i < exec->count; ++i)
            if (exec->children[i])
                release_exec_user_objects(exec->children[i], depth + 1);
    for (size_t i = 0; i < exec->retired_child_count; ++i)
        release_exec_user_objects(exec->retired_children[i], depth + 1);
    nvk_user_object_set_destroy(exec->user_objects, exec->user_object_count);
    exec->user_objects = NULL;
    exec->user_object_count = 0;
    exec->user_object_capacity = 0;
}

static CUresult create_user_object_launch_lease(CUgraphExec exec,
                                                CUcontext context,
                                                DeferredUserObjectLease **out)
{
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    DeferredUserObjectLease *lease = calloc(1, sizeof(*lease));
    if (!lease)
        return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult result = collect_exec_user_objects(
        exec, &lease->user_objects, &lease->user_object_count,
        &lease->user_object_capacity, 0);
    if (result != CUDA_SUCCESS) {
        nvk_user_object_set_destroy(lease->user_objects,
                                    lease->user_object_count);
        free(lease);
        return result;
    }
    if (!lease->user_object_count) {
        free(lease);
        return CUDA_SUCCESS;
    }
    lease->context = context;
    *out = lease;
    return CUDA_SUCCESS;
}

static void append_user_object_lease(DeferredUserObjectLease *lease)
{
    if (!lease)
        return;
    lease->next = deferred_user_object_leases;
    deferred_user_object_leases = lease;
}

void nvk_graph_reap_user_object_leases(CUcontext context,
                                      uint64_t completed_serial)
{
    DeferredUserObjectLease **link = &deferred_user_object_leases;
    while (*link) {
        DeferredUserObjectLease *lease = *link;
        if (lease->context != context || lease->serial > completed_serial) {
            link = &lease->next;
            continue;
        }
        *link = lease->next;
        nvk_user_object_set_destroy(lease->user_objects,
                                    lease->user_object_count);
        free(lease);
    }
}

CUresult cuGraphLaunch(CUgraphExec handle, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    unsigned int flags;
    CUresult result = stream_context(stream, &context, &flags);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, handle);
    if (!exec)
        return CUDA_ERROR_INVALID_VALUE;
    result = nvk_graph_check_stream(context, stream);
    if (result != CUDA_SUCCESS)
        return result;

    /* The supported driver streams share one ordered GPU queue. Submit graph
     * nodes in topological order and associate completions with the launch
     * stream. Revalidate resources before any submission from this launch. */
    replay_phase = GRAPH_REPLAY_VALIDATE;
    result = replay_exec_snapshot(exec, stream);
    if (exec->memory_nodes)
        for (size_t i = 0; i < exec->count; ++i)
            if (exec->nodes[i]->allocation)
                nvk_graph_clear_allocation_validation(exec->nodes[i]->allocation);
    DeferredUserObjectLease *lease = NULL;
    if (result == CUDA_SUCCESS)
        result = create_user_object_launch_lease(exec, context, &lease);
    if (result == CUDA_SUCCESS)
        result = nvk_graph_flush_launches(context);
    if (result == CUDA_SUCCESS) {
        replay_phase = GRAPH_REPLAY_ENQUEUE;
        result = replay_exec_snapshot(exec, stream);
        CUresult submit_result = nvk_graph_flush_launches(context);
        if (result == CUDA_SUCCESS)
            result = submit_result;
    }
    replay_phase = GRAPH_REPLAY_NONE;
    if (lease) {
        uint64_t serial = 0;
        CUresult serial_result = nvk_graph_stream_last_submission(
            context, stream, &serial);
        if (serial_result != CUDA_SUCCESS) {
            lease->serial = UINT64_MAX;
            append_user_object_lease(lease);
            if (result == CUDA_SUCCESS)
                result = serial_result;
        } else if (!serial) {
            nvk_user_object_set_destroy(lease->user_objects,
                                        lease->user_object_count);
            free(lease);
        } else {
            lease->serial = serial;
            append_user_object_lease(lease);
        }
    }
    return result;
}

CUresult cuGraphExecDestroy(CUgraphExec handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, handle);
    if (!exec)
        return CUDA_ERROR_INVALID_VALUE;
    delete_exec(exec);
    return CUDA_SUCCESS;
}

static CUresult validate_child_graph_replacement(CUgraphExec previous,
                                                 CUgraph candidate,
                                                 unsigned depth)
{
    if (!previous || !candidate || depth > CUDA_GRAPH_MAX_NESTING ||
        candidate->streams || candidate->invalidated || candidate->memory_nodes ||
        has_annotated_edges(previous->edges, previous->edge_count) ||
        has_annotated_edges(candidate->edges, candidate->edge_count) ||
        previous->count != candidate->count ||
        previous->edge_count != candidate->edge_count)
        return CUDA_ERROR_INVALID_VALUE;

    for (size_t i = 0; i < candidate->count; ++i)
        if (candidate->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_ALLOC ||
            candidate->nodes[i]->type == CU_GRAPH_NODE_TYPE_MEM_FREE)
            return CUDA_ERROR_INVALID_VALUE;

    for (size_t i = 0; i < candidate->edge_count; ++i) {
        const GraphEdge *edge = &candidate->edges[i];
        if (find_edge(previous->edges, previous->edge_count,
                      edge->from, edge->to, &edge->data) == SIZE_MAX)
            return CUDA_ERROR_INVALID_VALUE;
    }

    for (size_t i = 0; i < candidate->count; ++i) {
        const GraphNode *old = previous->nodes[i];
        const GraphNode *node = candidate->nodes[i];
        if (old->type != node->type)
            return CUDA_ERROR_INVALID_VALUE;
        if (node->type == CU_GRAPH_NODE_TYPE_GRAPH) {
            if (!previous->children || !previous->children[i] || !node->child_graph)
                return CUDA_ERROR_INVALID_VALUE;
            CUresult result = validate_child_graph_replacement(
                previous->children[i], node->child_graph, depth + 1);
            if (result != CUDA_SUCCESS)
                return result;
        } else if (node->type == CU_GRAPH_NODE_TYPE_MEMCPY &&
                   old->command.memory.operation != node->command.memory.operation) {
            return CUDA_ERROR_INVALID_VALUE;
        } else if (node->type == CU_GRAPH_NODE_TYPE_KERNEL &&
                   !nvk_graph_kernel_live(node->command.kernel.function,
                                          node->command.kernel.identity)) {
            return CUDA_ERROR_INVALID_VALUE;
        } else if (event_node_type(node->type) &&
                   nvk_graph_validate_event(node->command.event,
                       node->type == CU_GRAPH_NODE_TYPE_WAIT_EVENT) != CUDA_SUCCESS) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}

#ifdef cuGraphExecKernelNodeSetParams
#undef cuGraphExecKernelNodeSetParams
#endif

static CUresult copy_kernel_arguments(CUfunction function,
                                      uint32_t parameter_count,
                                      void **kernel_params,
                                      void **extra,
                                      void ***arguments_out,
                                      size_t **argument_sizes_out,
                                      size_t *argument_bytes_out,
                                      void **packed_arguments_out,
                                      size_t *packed_arguments_size_out)
{
    *arguments_out = NULL;
    *argument_sizes_out = NULL;
    *argument_bytes_out = 0;
    *packed_arguments_out = NULL;
    *packed_arguments_size_out = 0;
    if (kernel_params && extra)
        return CUDA_ERROR_INVALID_VALUE;
    if (!parameter_count && !extra)
        return CUDA_SUCCESS;
    if (parameter_count && !kernel_params && !extra)
        return CUDA_ERROR_INVALID_VALUE;
    if (parameter_count > CUDA_KERNEL_MAX_PARAMETERS ||
        (size_t)parameter_count > SIZE_MAX / sizeof(void *) ||
        (size_t)parameter_count > SIZE_MAX / sizeof(size_t))
        return CUDA_ERROR_INVALID_VALUE;

    size_t *argument_sizes = parameter_count
        ? malloc((size_t)parameter_count * sizeof(*argument_sizes)) : NULL;
    if (parameter_count && !argument_sizes)
        return CUDA_ERROR_OUT_OF_MEMORY;
    size_t argument_bytes = (size_t)parameter_count * sizeof(void *);
    struct CudaKernelParameter parameter_metadata[CUDA_KERNEL_MAX_PARAMETERS];
    void *extra_arguments[CUDA_KERNEL_MAX_PARAMETERS];
    for (uint32_t i = 0; i < parameter_count; ++i) {
        if (kernel_params && !kernel_params[i]) {
            free(argument_sizes);
            return CUDA_ERROR_INVALID_VALUE;
        }
        CUresult result = nvkCuFunctionGetParameterInfo(
            function, i, &parameter_metadata[i].offset,
            &parameter_metadata[i].size);
        if (result != CUDA_SUCCESS) {
            free(argument_sizes);
            return result;
        }
        if (!parameter_metadata[i].size) {
            free(argument_sizes);
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        if ((size_t)parameter_metadata[i].size > SIZE_MAX - argument_bytes) {
            free(argument_sizes);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        argument_sizes[i] = parameter_metadata[i].size;
        argument_bytes += parameter_metadata[i].size;
    }

    if (extra && parameter_count) {
        CUresult result = nvk_cuda_kernel_arguments_from_extra(
            extra, parameter_count, parameter_metadata, extra_arguments,
            CUDA_KERNEL_MAX_PARAMETERS);
        if (result != CUDA_SUCCESS) {
            free(argument_sizes);
            return result;
        }
    }

    if (!parameter_count) {
        CUresult result = nvk_cuda_kernel_arguments_from_extra(
            extra, 0, NULL, NULL, 0);
        if (result != CUDA_SUCCESS)
            return result;
        return CUDA_SUCCESS;
    }

    void **arguments = malloc(argument_bytes);
    if (!arguments) {
        free(argument_sizes);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    char *data = (char *)(arguments + parameter_count);
    for (uint32_t i = 0; i < parameter_count; ++i) {
        const size_t size = argument_sizes[i];
        const void *source = extra ? extra_arguments[i] : kernel_params[i];
        memcpy(data, source, size);
        arguments[i] = data;
        data += size;
    }
    if (extra) {
        CUresult result = pack_kernel_arguments(
            function, parameter_count, argument_sizes, arguments,
            packed_arguments_out, packed_arguments_size_out);
        if (result != CUDA_SUCCESS) {
            free(arguments);
            free(argument_sizes);
            return result;
        }
    }
    *arguments_out = arguments;
    *argument_sizes_out = argument_sizes;
    *argument_bytes_out = argument_bytes;
    return CUDA_SUCCESS;
}

static CUresult pack_kernel_arguments(CUfunction function,
                                      uint32_t parameter_count,
                                      const size_t *argument_sizes,
                                      void **arguments,
                                      void **packed_arguments_out,
                                      size_t *packed_arguments_size_out)
{
    if (!packed_arguments_out || !packed_arguments_size_out ||
        (parameter_count && (!argument_sizes || !arguments)) ||
        parameter_count > CUDA_KERNEL_MAX_PARAMETERS)
        return CUDA_ERROR_INVALID_VALUE;
    *packed_arguments_out = NULL;
    *packed_arguments_size_out = 0;
    if (!parameter_count)
        return CUDA_SUCCESS;

    struct CudaKernelParameter metadata[CUDA_KERNEL_MAX_PARAMETERS];
    size_t extent = 0;
    for (uint32_t i = 0; i < parameter_count; ++i) {
        if (!arguments[i] || !argument_sizes[i])
            return CUDA_ERROR_INVALID_VALUE;
        CUresult result = nvkCuFunctionGetParameterInfo(
            function, i, &metadata[i].offset, &metadata[i].size);
        if (result != CUDA_SUCCESS)
            return result;
        if (!metadata[i].size || metadata[i].size != argument_sizes[i])
            return CUDA_ERROR_INVALID_VALUE;
        const size_t offset = metadata[i].offset;
        const size_t size = metadata[i].size;
        if (offset > SIZE_MAX - size)
            return CUDA_ERROR_OUT_OF_MEMORY;
        if (offset + size > extent)
            extent = offset + size;
    }
    if (!extent)
        return CUDA_ERROR_INVALID_VALUE;

    /* Only copy bytes covered by declared parameters. Gaps are zero-filled,
     * and caller-provided trailing BUFFER_SIZE bytes are never retained. */
    void *packed = calloc(1, extent);
    if (!packed)
        return CUDA_ERROR_OUT_OF_MEMORY;
    for (uint32_t i = 0; i < parameter_count; ++i)
        memcpy((char *)packed + metadata[i].offset, arguments[i], metadata[i].size);

    *packed_arguments_out = packed;
    *packed_arguments_size_out = extent;
    return CUDA_SUCCESS;
}

static void set_node_extra_options(GraphNode *node)
{
    memset(node->packed_extra, 0, sizeof(node->packed_extra));
    if (!node->arguments_from_extra)
        return;
    if (!node->command.kernel.parameter_count) {
        node->packed_extra[0] = CU_LAUNCH_PARAM_END;
        return;
    }
    node->packed_extra[0] = CU_LAUNCH_PARAM_BUFFER_POINTER;
    node->packed_extra[1] = node->packed_arguments;
    node->packed_extra[2] = CU_LAUNCH_PARAM_BUFFER_SIZE;
    node->packed_extra[3] = &node->packed_arguments_size;
    node->packed_extra[4] = CU_LAUNCH_PARAM_END;
}

static CUresult graph_exec_kernel_node_set_params(
    CUgraphExec exec_handle, CUgraphNode node_handle,
    CUfunction function, unsigned int grid_x, unsigned int grid_y,
    unsigned int grid_z, unsigned int block_x, unsigned int block_y,
    unsigned int block_z, unsigned int shared_memory_bytes,
    void **kernel_params, void **extra)
{
    if (kernel_params && extra)
        return CUDA_ERROR_INVALID_VALUE;
    if (!grid_x || !grid_y || !grid_z || !block_x || !block_y || !block_z)
        return CUDA_ERROR_INVALID_VALUE;

    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, exec_handle);
    CUgraph source = exec ? find_graph(context, exec->source_graph) : NULL;
    if (!exec || !source || exec->context != context)
        return CUDA_ERROR_INVALID_VALUE;

    size_t source_index = node_index(source, node_handle);
    if (source_index == SIZE_MAX ||
        source->nodes[source_index]->type != CU_GRAPH_NODE_TYPE_KERNEL)
        return CUDA_ERROR_INVALID_VALUE;

    const size_t exec_index = exec_source_node_index(exec, node_handle);
    if (exec_index == SIZE_MAX ||
        exec->nodes[exec_index]->type != CU_GRAPH_NODE_TYPE_KERNEL)
        return CUDA_ERROR_INVALID_VALUE;

    GraphNode *old = exec->nodes[exec_index];
    const CudaGraphKernel *old_kernel = &old->command.kernel;
    if (!function)
        return CUDA_ERROR_INVALID_VALUE;
    if (!nvk_graph_kernel_live(old_kernel->function, old_kernel->identity))
        return CUDA_ERROR_INVALID_HANDLE;

    const void *function_identity = NULL;
    result = nvk_graph_kernel_get_identity(context, function, &function_identity);
    if (result != CUDA_SUCCESS)
        return result;
    uint32_t parameter_count = 0;
    result = nvkCuFunctionGetParameterCount(function, &parameter_count);
    if (result != CUDA_SUCCESS)
        return result;

    /* Match cuLaunchKernel's known shared-memory bound check. If this
     * backend could not read the limit from the cubin, launch-time validation
     * retains the same behavior and performs the final check. */
    if (shared_memory_bytes) {
        int max_shared = 0;
        result = cuFuncGetAttribute(&max_shared,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, function);
        if (result == CUDA_SUCCESS && max_shared >= 0 &&
            shared_memory_bytes > (unsigned int)max_shared)
            return CUDA_ERROR_INVALID_VALUE;
        if (result == CUDA_ERROR_INVALID_CONTEXT ||
            result == CUDA_ERROR_INVALID_HANDLE)
            return result;
    }

    void **arguments = NULL;
    size_t *argument_sizes = NULL;
    size_t argument_bytes = 0;
    void *packed_arguments = NULL;
    size_t packed_arguments_size = 0;
    result = copy_kernel_arguments(function, parameter_count, kernel_params, extra,
                                   &arguments, &argument_sizes, &argument_bytes,
                                   &packed_arguments,
                                   &packed_arguments_size);
    if (result != CUDA_SUCCESS)
        return result;

    GraphNode *replacement = NULL;
    result = clone_kernel_node(old, old->handle, NULL, NULL, NULL, &replacement);
    if (result != CUDA_SUCCESS) {
        free(arguments);
        free(argument_sizes);
        free(packed_arguments);
        return result;
    }
    result = retain_cloned_node_owner(old, replacement);
    if (result != CUDA_SUCCESS) {
        free_node(replacement);
        free(arguments);
        free(argument_sizes);
        free(packed_arguments);
        return result;
    }
    replacement->cloned_from = old->cloned_from;
    free(replacement->arguments);
    free(replacement->argument_sizes);
    free(replacement->packed_arguments);
    replacement->arguments = arguments;
    replacement->argument_sizes = argument_sizes;
    replacement->argument_bytes = argument_bytes;
    replacement->arguments_from_extra = extra != NULL;
    replacement->packed_arguments = packed_arguments;
    replacement->packed_arguments_size = packed_arguments_size;
    replacement->command.kernel.function = function;
    replacement->command.kernel.identity = function_identity;
    replacement->command.kernel.parameter_count = parameter_count;
    replacement->command.kernel.grid[0] = grid_x;
    replacement->command.kernel.grid[1] = grid_y;
    replacement->command.kernel.grid[2] = grid_z;
    replacement->command.kernel.block[0] = block_x;
    replacement->command.kernel.block[1] = block_y;
    replacement->command.kernel.block[2] = block_z;
    replacement->command.kernel.shared = shared_memory_bytes;
    const NvkCudaGraphRuntimeFunctionToken runtime_token =
        nvk_graph_runtime_function_token_current();
    replacement->command.kernel.runtime_function_token = runtime_token.token;
    replacement->command.kernel.runtime_function_kind = runtime_token.kind;
    set_node_extra_options(replacement);

    /* NVK consumes pParams synchronously while recording vkCmdCuLaunchKernelNVX:
     * it copies each value into command-buffer-owned upload memory before the
     * launch call returns. Graph replays therefore do not retain this host
     * parameter arena after cuGraphLaunch has recorded/submitted the nodes. */
    exec->nodes[exec_index] = replacement;
    free_node(old);
    return CUDA_SUCCESS;
}

static void fill_kernel_node_params_v1(const GraphNode *node,
                                      CUDA_KERNEL_NODE_PARAMS_v1 *params)
{
    *params = (CUDA_KERNEL_NODE_PARAMS_v1){
        .func = node->command.kernel.function,
        .gridDimX = node->command.kernel.grid[0],
        .gridDimY = node->command.kernel.grid[1],
        .gridDimZ = node->command.kernel.grid[2],
        .blockDimX = node->command.kernel.block[0],
        .blockDimY = node->command.kernel.block[1],
        .blockDimZ = node->command.kernel.block[2],
        .sharedMemBytes = node->command.kernel.shared,
        .kernelParams = node->arguments_from_extra ? NULL : node->arguments,
        .extra = node->arguments_from_extra ? (void **)node->packed_extra : NULL
    };
}

#ifdef cuGraphKernelNodeGetParams
#undef cuGraphKernelNodeGetParams
#endif
#ifdef cuGraphKernelNodeSetParams
#undef cuGraphKernelNodeSetParams
#endif

CUresult cuGraphKernelNodeGetParams(CUgraphNode handle,
                                    CUDA_KERNEL_NODE_PARAMS_v1 *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params)
        return CUDA_ERROR_INVALID_VALUE;
    memset(params, 0, sizeof(*params));
    GraphNode *node = NULL;
    CUresult result = get_graph_node(handle, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_KERNEL)
        return CUDA_ERROR_INVALID_VALUE;
    fill_kernel_node_params_v1(node, params);
    return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeGetParams_v2(CUgraphNode handle,
                                       CUDA_KERNEL_NODE_PARAMS_v2 *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params)
        return CUDA_ERROR_INVALID_VALUE;
    memset(params, 0, sizeof(*params));
    CUgraph graph = NULL;
    GraphNode *node = NULL;
    CUresult result = locate_graph_node(handle, &graph, NULL, &node);
    if (result != CUDA_SUCCESS)
        return result;
    if (node->type != CU_GRAPH_NODE_TYPE_KERNEL)
        return CUDA_ERROR_INVALID_VALUE;
    CUDA_KERNEL_NODE_PARAMS_v1 params_v1;
    fill_kernel_node_params_v1(node, &params_v1);
    *params = (CUDA_KERNEL_NODE_PARAMS_v2){
        .func = params_v1.func,
        .gridDimX = params_v1.gridDimX,
        .gridDimY = params_v1.gridDimY,
        .gridDimZ = params_v1.gridDimZ,
        .blockDimX = params_v1.blockDimX,
        .blockDimY = params_v1.blockDimY,
        .blockDimZ = params_v1.blockDimZ,
        .sharedMemBytes = params_v1.sharedMemBytes,
        .kernelParams = params_v1.kernelParams,
        .extra = params_v1.extra,
        .ctx = graph->context
    };
    return CUDA_SUCCESS;
}

static CUresult graph_kernel_node_set_params(
    CUgraphNode handle, CUfunction function,
    unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
    unsigned int block_x, unsigned int block_y, unsigned int block_z,
    unsigned int shared_memory_bytes, void **kernel_params, void **extra)
{
    if (kernel_params && extra)
        return CUDA_ERROR_INVALID_VALUE;
    if (!grid_x || !grid_y || !grid_z || !block_x || !block_y || !block_z)
        return CUDA_ERROR_INVALID_VALUE;
    if (!function)
        return CUDA_ERROR_INVALID_VALUE;

    CUgraph graph = NULL;
    size_t index = 0;
    GraphNode *old = NULL;
    CUresult result = locate_graph_node(handle, &graph, &index, &old);
    if (result != CUDA_SUCCESS)
        return result;
    if (old->type != CU_GRAPH_NODE_TYPE_KERNEL)
        return CUDA_ERROR_INVALID_VALUE;
    if (graph->streams)
        return CUDA_ERROR_ILLEGAL_STATE;
    if (graph->invalidated)
        return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (!nvk_graph_kernel_live(old->command.kernel.function,
                               old->command.kernel.identity))
        return CUDA_ERROR_INVALID_HANDLE;

    const void *identity = NULL;
    result = nvk_graph_kernel_get_identity(graph->context, function, &identity);
    if (result != CUDA_SUCCESS)
        return result;
    uint32_t parameter_count = 0;
    result = nvkCuFunctionGetParameterCount(function, &parameter_count);
    if (result != CUDA_SUCCESS)
        return result;
    if (shared_memory_bytes) {
        int max_shared = 0;
        result = cuFuncGetAttribute(&max_shared,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, function);
        if (result == CUDA_SUCCESS && max_shared >= 0 &&
            shared_memory_bytes > (unsigned int)max_shared)
            return CUDA_ERROR_INVALID_VALUE;
        if (result == CUDA_ERROR_INVALID_CONTEXT ||
            result == CUDA_ERROR_INVALID_HANDLE)
            return result;
    }

    void **arguments = NULL;
    size_t *argument_sizes = NULL;
    size_t argument_bytes = 0;
    void *packed_arguments = NULL;
    size_t packed_arguments_size = 0;
    result = copy_kernel_arguments(function, parameter_count, kernel_params, extra,
                                   &arguments, &argument_sizes, &argument_bytes,
                                   &packed_arguments,
                                   &packed_arguments_size);
    if (result != CUDA_SUCCESS)
        return result;

    GraphNode *replacement = new_node(CU_GRAPH_NODE_TYPE_KERNEL);
    if (!replacement) {
        free(arguments);
        free(argument_sizes);
        free(packed_arguments);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    replacement->handle = old->handle;
    replacement->cloned_from = old->cloned_from;
    replacement->command.kernel = old->command.kernel;
    result = retain_cloned_node_owner(old, replacement);
    if (result != CUDA_SUCCESS) {
        free_node(replacement);
        free(arguments);
        free(argument_sizes);
        free(packed_arguments);
        return result;
    }
    replacement->arguments = arguments;
    replacement->argument_sizes = argument_sizes;
    replacement->argument_bytes = argument_bytes;
    replacement->arguments_from_extra = extra != NULL;
    replacement->packed_arguments = packed_arguments;
    replacement->packed_arguments_size = packed_arguments_size;
    replacement->command.kernel.function = function;
    replacement->command.kernel.identity = identity;
    replacement->command.kernel.parameter_count = parameter_count;
    replacement->command.kernel.grid[0] = grid_x;
    replacement->command.kernel.grid[1] = grid_y;
    replacement->command.kernel.grid[2] = grid_z;
    replacement->command.kernel.block[0] = block_x;
    replacement->command.kernel.block[1] = block_y;
    replacement->command.kernel.block[2] = block_z;
    replacement->command.kernel.shared = shared_memory_bytes;
    const NvkCudaGraphRuntimeFunctionToken runtime_token =
        nvk_graph_runtime_function_token_current();
    replacement->command.kernel.runtime_function_token = runtime_token.token;
    replacement->command.kernel.runtime_function_kind = runtime_token.kind;
    set_node_extra_options(replacement);

    /* Graph snapshots share immutable nodes. Replacing the source slot drops
     * only its reference; instantiated executables keep their old values. */
    graph->nodes[index] = replacement;
    free_node(old);
    return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeSetParams(CUgraphNode handle,
                                    const CUDA_KERNEL_NODE_PARAMS_v1 *candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!candidate)
        return CUDA_ERROR_INVALID_VALUE;
    CUDA_KERNEL_NODE_PARAMS_v1 params;
    memcpy(&params, candidate, sizeof(params));
    return graph_kernel_node_set_params(
        handle, params.func,
        params.gridDimX, params.gridDimY, params.gridDimZ,
        params.blockDimX, params.blockDimY, params.blockDimZ,
        params.sharedMemBytes, params.kernelParams, params.extra);
}

CUresult cuGraphKernelNodeSetParams_v2(
    CUgraphNode handle, const CUDA_KERNEL_NODE_PARAMS_v2 *candidate)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!candidate)
        return CUDA_ERROR_INVALID_VALUE;
    CUDA_KERNEL_NODE_PARAMS_v2 params;
    memcpy(&params, candidate, sizeof(params));
    CUfunction function = NULL;
    CUresult result = resolve_graph_kernel_function(&params, &function);
    if (result != CUDA_SUCCESS)
        return result;
    return graph_kernel_node_set_params(
        handle, function,
        params.gridDimX, params.gridDimY, params.gridDimZ,
        params.blockDimX, params.blockDimY, params.blockDimZ,
        params.sharedMemBytes, params.kernelParams, params.extra);
}

CUresult cuGraphExecKernelNodeSetParams(
    CUgraphExec exec, CUgraphNode node,
    const CUDA_KERNEL_NODE_PARAMS_v1 *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params)
        return CUDA_ERROR_INVALID_VALUE;
    return graph_exec_kernel_node_set_params(
        exec, node, params->func,
        params->gridDimX, params->gridDimY, params->gridDimZ,
        params->blockDimX, params->blockDimY, params->blockDimZ,
        params->sharedMemBytes, params->kernelParams, params->extra);
}

CUresult cuGraphExecKernelNodeSetParams_v2(
    CUgraphExec exec, CUgraphNode node,
    const CUDA_KERNEL_NODE_PARAMS_v2 *params)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!params)
        return CUDA_ERROR_INVALID_VALUE;
    CUfunction function = NULL;
    CUresult result = resolve_graph_kernel_function(params, &function);
    if (result != CUDA_SUCCESS)
        return result;
    return graph_exec_kernel_node_set_params(
        exec, node, function,
        params->gridDimX, params->gridDimY, params->gridDimZ,
        params->blockDimX, params->blockDimY, params->blockDimZ,
        params->sharedMemBytes, params->kernelParams, params->extra);
}

CUresult cuGraphExecChildGraphNodeSetParams(CUgraphExec exec_handle,
                                            CUgraphNode node_handle,
                                            CUgraph child_graph_handle)
{
    NVK_CUDA_DRIVER_GUARD();
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, exec_handle);
    CUgraph source = exec ? find_graph(context, exec->source_graph) : NULL;
    CUgraph candidate = find_graph(context, child_graph_handle);
    if (!exec || !source || !candidate || candidate->streams || candidate->invalidated)
        return CUDA_ERROR_INVALID_VALUE;

    size_t source_index = node_index(source, node_handle);
    if (source_index == SIZE_MAX ||
        source->nodes[source_index]->type != CU_GRAPH_NODE_TYPE_GRAPH)
        return CUDA_ERROR_INVALID_VALUE;

    /* DestroyNode compacts the source graph's node array, but executable
     * snapshots preserve their instantiation-time order. Resolve hNode by
     * token in both arrays instead of assuming their indices still match. */
    size_t exec_index = SIZE_MAX;
    for (size_t i = 0; i < exec->count; ++i)
        if (exec->nodes[i]->handle == node_handle) {
            exec_index = i;
            break;
        }
    if (exec_index == SIZE_MAX ||
        exec->nodes[exec_index]->type != CU_GRAPH_NODE_TYPE_GRAPH ||
        !exec->children || !exec->children[exec_index])
        return CUDA_ERROR_INVALID_VALUE;

    result = validate_child_graph_replacement(exec->children[exec_index], candidate,
                                              source->depth + 1);
    if (result != CUDA_SUCCESS)
        return result;

    CUgraphExec replacement = NULL;
    result = build_exec_snapshot(candidate, 0, false, false,
                                 source->depth + 1, &replacement);
    if (result != CUDA_SUCCESS)
        return result;

    if (exec->retired_child_count == SIZE_MAX) {
        delete_exec_object(replacement);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUgraphExec *retired = grow_array(exec->retired_children,
                                      &exec->retired_child_capacity,
                                      exec->retired_child_count + 1,
                                      sizeof(*exec->retired_children));
    if (!retired) {
        delete_exec_object(replacement);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    exec->retired_children = retired;
    CUgraphExec previous = exec->children[exec_index];
    exec->retired_children[exec->retired_child_count++] = previous;
    exec->children[exec_index] = replacement;
    /* Graph launches hold their own references through the completion serial.
     * Drop the old snapshot's references now, while keeping its node snapshot
     * alive for any earlier queued launch. */
    release_exec_user_objects(previous, 0);
    return CUDA_SUCCESS;
}

CUresult cuGraphExecUpdate_v2(CUgraphExec exec_handle, CUgraph graph_handle,
                              CUgraphExecUpdateResultInfo *info)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!info)
        return CUDA_ERROR_INVALID_VALUE;
    *info = (CUgraphExecUpdateResultInfo){.result = CU_GRAPH_EXEC_UPDATE_ERROR};
    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraphExec exec = find_exec(context, exec_handle);
    CUgraph graph = find_graph(context, graph_handle);
    if (!exec || !graph || graph->streams)
        return CUDA_ERROR_INVALID_VALUE;
    if (has_annotated_edges(exec->edges, exec->edge_count) ||
        has_annotated_edges(graph->edges, graph->edge_count)) {
        info->result = CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED;
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (exec->memory_nodes || graph->memory_nodes)
        return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    if (exec->count != graph->count) {
        info->result = CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED;
        return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    }
    if (exec->edge_count != graph->edge_count) {
        info->result = CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED;
        return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
    }
    for (size_t i = 0; i < graph->edge_count; ++i) {
        const GraphEdge *edge = &graph->edges[i];
        if (find_edge(exec->edges, exec->edge_count, edge->from, edge->to, NULL) == SIZE_MAX) {
            info->result = CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED;
            info->errorNode = graph->nodes[edge->to]->handle;
            info->errorFromNode = graph->nodes[edge->from]->handle;
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
        }
    }
    for (size_t i = 0; i < graph->count; ++i) {
        const GraphNode *old = exec->nodes[i], *node = graph->nodes[i];
        if (old->type != node->type) {
            info->result = CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED;
            info->errorNode = node->handle;
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
        }
        if (node->type == CU_GRAPH_NODE_TYPE_GRAPH) {
            info->result = CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED;
            info->errorNode = node->handle;
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        if (node->type == CU_GRAPH_NODE_TYPE_MEMCPY &&
            old->command.memory.operation != node->command.memory.operation) {
            info->result = CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED;
            info->errorNode = node->handle;
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
        }
        if (node->type == CU_GRAPH_NODE_TYPE_KERNEL &&
            !nvk_graph_kernel_live(node->command.kernel.function, node->command.kernel.identity)) {
            info->result = CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE;
            info->errorNode = node->handle;
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
        }
        if (event_node_type(node->type) &&
            nvk_graph_validate_event(node->command.event,
                node->type == CU_GRAPH_NODE_TYPE_WAIT_EVENT) != CUDA_SUCCESS) {
            info->result = CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED;
            info->errorNode = node->handle;
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
        }
    }
    size_t *new_order = NULL;
    result = graph_topological_order(graph->count, graph->edges,
                                     graph->edge_count, &new_order);
    if (result != CUDA_SUCCESS)
        return result;
    GraphEdge *new_edges = graph->edge_count
        ? malloc(graph->edge_count * sizeof(*new_edges)) : NULL;
    if (graph->edge_count && !new_edges) {
        free(new_order);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (graph->edge_count)
        memcpy(new_edges, graph->edges, graph->edge_count * sizeof(*new_edges));
    CudaGraphUserObjectRef *new_user_objects = NULL;
    size_t new_user_object_count = 0, new_user_object_capacity = 0;
    result = nvk_user_object_set_clone(
        &new_user_objects, &new_user_object_count, &new_user_object_capacity,
        graph->user_objects, graph->user_object_count);
    if (result != CUDA_SUCCESS) {
        nvk_user_object_set_destroy(new_user_objects, new_user_object_count);
        free(new_edges);
        free(new_order);
        return result;
    }
    for (size_t i = 0; i < graph->count; ++i) {
        free_node(exec->nodes[i]);
        exec->nodes[i] = graph->nodes[i];
        exec->nodes[i]->references++;
    }
    free(exec->edges);
    free(exec->order);
    exec->edges = new_edges;
    exec->edge_count = graph->edge_count;
    exec->order = new_order;
    CudaGraphUserObjectRef *old_user_objects = exec->user_objects;
    size_t old_user_object_count = exec->user_object_count;
    exec->user_objects = new_user_objects;
    exec->user_object_count = new_user_object_count;
    exec->user_object_capacity = new_user_object_capacity;
    nvk_user_object_set_destroy(old_user_objects, old_user_object_count);
    info->result = CU_GRAPH_EXEC_UPDATE_SUCCESS;
    return CUDA_SUCCESS;
}

static const char *graph_dot_node_name(CUgraphNodeType type)
{
    switch (type) {
    case CU_GRAPH_NODE_TYPE_KERNEL: return "Kernel";
    case CU_GRAPH_NODE_TYPE_MEMCPY: return "Memcpy";
    case CU_GRAPH_NODE_TYPE_MEMSET: return "Memset";
    case CU_GRAPH_NODE_TYPE_HOST: return "Host";
    case CU_GRAPH_NODE_TYPE_GRAPH: return "Child Graph";
    case CU_GRAPH_NODE_TYPE_EMPTY: return "Empty";
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT: return "Event Wait";
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD: return "Event Record";
    case CU_GRAPH_NODE_TYPE_MEM_ALLOC: return "Memory Alloc";
    case CU_GRAPH_NODE_TYPE_MEM_FREE: return "Memory Free";
    }
    return "Unknown";
}

static const char *graph_dot_copy_direction(CudaGraphOperation operation)
{
    switch (operation) {
    case GRAPH_COPY_H_TO_D: return "HtoD";
    case GRAPH_COPY_D_TO_H: return "DtoH";
    case GRAPH_COPY_D_TO_D: return "DtoD";
    default: return "Unknown";
    }
}

static void graph_dot_write_label(FILE *out, const char *text)
{
    for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
        if (*p == '"' || *p == '\\')
            fputc('\\', out);
        fputc(*p < 32u || *p == 127u ? '?' : *p, out);
    }
}

static void graph_dot_write_kernel(FILE *out, const CudaGraphKernel *kernel,
                                   unsigned int flags)
{
    const char *name = nvk_graph_kernel_name(kernel->function, kernel->identity);
    fputs("\\n", out);
    graph_dot_write_label(out, name ? name : "<unloaded>");
    if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_KERNEL_NODE_PARAMS) {
        const char *type = (flags & CU_GRAPH_DEBUG_DOT_FLAGS_RUNTIME_TYPES)
            ? "cudaKernelNodeParams" : "CUDA_KERNEL_NODE_PARAMS";
        fprintf(out, "\\n%s grid=(%u,%u,%u) block=(%u,%u,%u) shared=%u parameters=%zu",
                type, kernel->grid[0], kernel->grid[1], kernel->grid[2],
                kernel->block[0], kernel->block[1], kernel->block[2],
                kernel->shared, kernel->parameter_count);
    }
    if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_KERNEL_NODE_ATTRIBUTES)
        fputs("\\npriority=0 cooperative=0 cluster=(0,0,0)", out);
    if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_HANDLES)
        fprintf(out, "\\nfunction=%p", (void *)kernel->function);
}

static void graph_dot_write_node(FILE *out, const GraphNode *node, size_t id,
                                 unsigned int flags)
{
    fprintf(out, "  n%zu [label=\"%s %zu", id, graph_dot_node_name(node->type), id);
    switch (node->type) {
    case CU_GRAPH_NODE_TYPE_KERNEL:
        graph_dot_write_kernel(out, &node->command.kernel, flags);
        break;
    case CU_GRAPH_NODE_TYPE_MEMCPY: {
        const CudaGraphMemory *copy = &node->command.memory;
        fprintf(out, " %s", graph_dot_copy_direction(copy->operation));
        if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_MEMCPY_NODE_PARAMS) {
            fprintf(out, "\\nbytes=%zu", copy->bytes);
            if (copy->host_source)
                fprintf(out, " src=%p", (void *)copy->host_source);
            else
                fprintf(out, " src=0x%" PRIx64, copy->source);
            if (copy->host_destination)
                fprintf(out, " dst=%p", copy->host_destination);
            else
                fprintf(out, " dst=0x%" PRIx64, copy->destination);
        }
        break;
    }
    case CU_GRAPH_NODE_TYPE_MEMSET:
        if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_MEMSET_NODE_PARAMS) {
            const CudaGraphMemory *memory = &node->command.memory;
            if (memory->element_size == 1) {
                fprintf(out, "\nbytes=%zu value=%u dst=0x%" PRIx64,
                        memory->bytes, (unsigned int)(memory->fill_pattern & 0xffu),
                        memory->destination);
            } else {
                fprintf(out, "\nbytes=%zu element=%zu width=%zu pattern=0x%08" PRIx32
                             " dst=0x%" PRIx64,
                        memory->bytes, memory->element_size,
                        memory->bytes / memory->element_size,
                        memory->fill_pattern, memory->destination);
            }
        }
        break;
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD:
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT:
        if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_EVENT_NODE_PARAMS)
            fprintf(out, "\\nevent=%p", (void *)node->command.event);
        break;
    case CU_GRAPH_NODE_TYPE_MEM_ALLOC:
        if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_MEM_ALLOC_NODE_PARAMS)
            fprintf(out, "\\nbytes=%zu address=0x%" PRIx64,
                    node->command.allocation.params.bytesize,
                    node->command.allocation.params.dptr);
        break;
    case CU_GRAPH_NODE_TYPE_MEM_FREE:
        if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_MEM_FREE_NODE_PARAMS)
            fprintf(out, "\\naddress=0x%" PRIx64, node->command.free_address);
        break;
    case CU_GRAPH_NODE_TYPE_EMPTY:
        break;
    case CU_GRAPH_NODE_TYPE_HOST:
        break;
    case CU_GRAPH_NODE_TYPE_GRAPH:
        if (node->child_graph)
            fprintf(out, "\\nnodes=%zu", node->child_graph->count);
        break;
    }
    if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_HANDLES)
        fprintf(out, "\\nnode=%p", (void *)node->handle);
    fputs("\"];\n", out);
}

CUresult cuGraphDebugDotPrint(CUgraph handle, const char *path, unsigned int flags)
{
    NVK_CUDA_DRIVER_GUARD();
    const unsigned int valid_flags = (CU_GRAPH_DEBUG_DOT_FLAGS_CONDITIONAL_NODE_PARAMS << 1) - 1u;
    if (!path || !*path || (flags & ~valid_flags))
        return CUDA_ERROR_INVALID_VALUE;

    CUcontext context;
    CUresult result = graph_context(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CUgraph graph = find_graph(context, handle);
    if (!graph || graph->streams)
        return CUDA_ERROR_INVALID_VALUE;

    if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_VERBOSE)
        flags |= valid_flags & ~CU_GRAPH_DEBUG_DOT_FLAGS_RUNTIME_TYPES;
    FILE *out = fopen(path, "w");
    if (!out)
        return CUDA_ERROR_OPERATING_SYSTEM;

    fputs("digraph CUDA {\n", out);
    for (size_t index = 0; index < graph->count; ++index)
        graph_dot_write_node(out, graph->nodes[index], index, flags);
    for (size_t index = 0; index < graph->edge_count; ++index) {
        const GraphEdge *edge = &graph->edges[index];
        fprintf(out, "  n%zu -> n%zu", edge->from, edge->to);
        if (flags & CU_GRAPH_DEBUG_DOT_FLAGS_EXTRA_TOPO_INFO)
            fprintf(out, " [label=\"edge=%zu type=%u from_port=%u to_port=%u\"]",
                    index, (unsigned)edge->data.type,
                    (unsigned)edge->data.from_port, (unsigned)edge->data.to_port);
        fputs(";\n", out);
    }
    fputs("}\n", out);
    const bool write_failed = ferror(out) != 0;
    const int close_result = fclose(out);
    return write_failed || close_result != 0 ? CUDA_ERROR_OPERATING_SYSTEM : CUDA_SUCCESS;
}
