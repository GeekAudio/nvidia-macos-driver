#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call) do { \
    cudaError_t status_ = (call); \
    if (status_ != cudaSuccess) { \
        fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorName(status_)); \
        goto cleanup; \
    } \
} while (0)

#define DRIVER_CHECK(call) do { \
    CUresult status_ = (call); \
    if (status_ != CUDA_SUCCESS) { \
        const char *name_ = NULL; \
        (void)cuGetErrorName(status_, &name_); \
        fprintf(stderr, "%s failed: %s\n", #call, name_ ? name_ : "unknown"); \
        goto cleanup; \
    } \
} while (0)

static int edge_data_equal(const cudaGraphEdgeData *left,
                           const cudaGraphEdgeData *right)
{
    return memcmp(left, right, sizeof(*left)) == 0;
}

static int edge_data_zero(const cudaGraphEdgeData *data)
{
    const cudaGraphEdgeData zero = {0};
    return edge_data_equal(data, &zero);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: runtime_graph_dependencies vector_add.cubin\n");
        return 2;
    }

    int passed = 0;
    CUmodule module = NULL;
    CUfunction function = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    void *device_a = NULL, *device_b = NULL, *device_c = NULL;
    if (cudaFree(NULL) != cudaSuccess) {
        fputs("could not initialize the CUDA Runtime primary context\n", stderr);
        goto cleanup;
    }
    DRIVER_CHECK(cuModuleLoad(&module, argv[1]));
    DRIVER_CHECK(cuModuleGetFunction(&function, module, "vector_add"));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&device_a, sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&device_b, sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&device_c, sizeof(unsigned int)));

    CUdeviceptr a = (CUdeviceptr)(uintptr_t)device_a;
    CUdeviceptr b = (CUdeviceptr)(uintptr_t)device_b;
    CUdeviceptr c = (CUdeviceptr)(uintptr_t)device_c;
    unsigned int length = 1;
    void *arguments[] = {&a, &b, &c, &length};
    DRIVER_CHECK(cuStreamBeginCapture_v2((CUstream)stream,
                                         CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    DRIVER_CHECK(cuLaunchKernel(function, 1, 1, 1, 128, 1, 1, 0,
                                (CUstream)stream, arguments, NULL));
    DRIVER_CHECK(cuLaunchKernel(function, 1, 1, 1, 128, 1, 1, 0,
                                (CUstream)stream, arguments, NULL));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

    cudaGraphNode_t nodes[2] = {NULL, NULL};
    size_t node_count = 2;
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes, &node_count));
    if (node_count != 2 || !nodes[0] || !nodes[1]) {
        fputs("captured graph did not contain two kernel nodes\n", stderr);
        goto cleanup;
    }

    size_t count = 0;
    CUDA_CHECK(cudaGraphGetEdges(graph, NULL, NULL, &count));
    if (count != 1) {
        fputs("count-only graph edge query returned the wrong count\n", stderr);
        goto cleanup;
    }
    CUDA_CHECK(cudaGraphNodeGetDependencies(nodes[1], NULL, &count));
    if (count != 1) {
        fputs("count-only dependency query returned the wrong count\n", stderr);
        goto cleanup;
    }
    count = 0;
    CUDA_CHECK(cudaGraphNodeGetDependentNodes(nodes[0], NULL, &count));
    if (count != 1) {
        fputs("count-only dependent-node query returned the wrong count\n", stderr);
        goto cleanup;
    }

    cudaGraphNode_t legacy_edges_from[2] = {NULL, NULL};
    cudaGraphNode_t legacy_edges_to[2] = {NULL, NULL};
    count = 2;
    CUDA_CHECK(cudaGraphGetEdges(graph, legacy_edges_from, legacy_edges_to, &count));
    if (count != 1 || legacy_edges_from[0] != nodes[0] ||
        legacy_edges_to[0] != nodes[1] || legacy_edges_from[1] || legacy_edges_to[1]) {
        fputs("legacy graph edge query failed\n", stderr);
        goto cleanup;
    }

    cudaGraphNode_t legacy_neighbors[2] = {NULL, NULL};
    count = 2;
    CUDA_CHECK(cudaGraphNodeGetDependencies(nodes[1], legacy_neighbors, &count));
    if (count != 1 || legacy_neighbors[0] != nodes[0] || legacy_neighbors[1]) {
        fputs("legacy incoming dependency query failed\n", stderr);
        goto cleanup;
    }
    legacy_neighbors[0] = legacy_neighbors[1] = NULL;
    count = 2;
    CUDA_CHECK(cudaGraphNodeGetDependentNodes(nodes[0], legacy_neighbors, &count));
    if (count != 1 || legacy_neighbors[0] != nodes[1] || legacy_neighbors[1]) {
        fputs("legacy outgoing dependency query failed\n", stderr);
        goto cleanup;
    }

    cudaGraphNode_t from[3] = {NULL, NULL, NULL};
    cudaGraphNode_t to[3] = {NULL, NULL, NULL};
    cudaGraphEdgeData data[3];
    memset(data, 0xa5, sizeof(data));
    count = 3;
    CUDA_CHECK(cudaGraphGetEdges_v2(graph, from, to, data, &count));
    const cudaGraphEdgeData default_data = {0};
    if (count != 1 || from[0] != nodes[0] || to[0] != nodes[1] ||
        !edge_data_zero(&data[0]) || from[1] || to[1] ||
        !edge_data_zero(&data[1]) || from[2] || to[2] ||
        !edge_data_zero(&data[2])) {
        fputs("Runtime v2 graph edge query or tail initialization failed\n", stderr);
        goto cleanup;
    }

    cudaGraphNode_t neighbors[2] = {NULL, NULL};
    cudaGraphEdgeData neighbor_data[2];
    memset(neighbor_data, 0xa5, sizeof(neighbor_data));
    count = 2;
    CUDA_CHECK(cudaGraphNodeGetDependencies_v2(nodes[1], neighbors,
                                               neighbor_data, &count));
    if (count != 1 || neighbors[0] != nodes[0] || neighbors[1] ||
        !edge_data_zero(&neighbor_data[0]) ||
        !edge_data_zero(&neighbor_data[1])) {
        fputs("Runtime v2 incoming edge query failed\n", stderr);
        goto cleanup;
    }
    neighbors[0] = neighbors[1] = NULL;
    memset(neighbor_data, 0xa5, sizeof(neighbor_data));
    count = 2;
    CUDA_CHECK(cudaGraphNodeGetDependentNodes_v2(nodes[0], neighbors,
                                                 neighbor_data, &count));
    if (count != 1 || neighbors[0] != nodes[1] || neighbors[1] ||
        !edge_data_zero(&neighbor_data[0]) ||
        !edge_data_zero(&neighbor_data[1])) {
        fputs("Runtime v2 outgoing edge query failed\n", stderr);
        goto cleanup;
    }

    const cudaGraphEdgeData annotated = {
        .from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
        .type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    };
    cudaGraphNode_t edge_from = nodes[0], edge_to = nodes[1];
    CUDA_CHECK(cudaGraphRemoveDependencies(graph, &edge_from, &edge_to, 1));
    CUDA_CHECK(cudaGraphAddDependencies(graph, &edge_from, &edge_to, 1));
    count = 0;
    CUDA_CHECK(cudaGraphGetEdges(graph, NULL, NULL, &count));
    if (count != 1) {
        fputs("legacy dependency insertion failed\n", stderr);
        goto cleanup;
    }
    CUDA_CHECK(cudaGraphRemoveDependencies(graph, &edge_from, &edge_to, 1));
    CUDA_CHECK(cudaGraphAddDependencies_v2(graph, &edge_from, &edge_to,
                                            &annotated, 1));

    const cudaGraphNode_t invalid_from[] = {nodes[1], nodes[0]};
    const cudaGraphNode_t invalid_to[] = {nodes[0], nodes[1]};
    const cudaGraphEdgeData invalid_data[] = {annotated, annotated};
    if (cudaGraphAddDependencies_v2(graph, invalid_from, invalid_to,
                                    invalid_data, 2) != cudaErrorInvalidValue) {
        fputs("Runtime v2 dependency insertion failed to reject an invalid batch\n",
              stderr);
        goto cleanup;
    }

    from[0] = to[0] = NULL;
    memset(data, 0xa5, sizeof(data));
    count = 3;
    CUDA_CHECK(cudaGraphGetEdges_v2(graph, from, to, data, &count));
    if (count != 1 || from[0] != nodes[0] || to[0] != nodes[1] ||
        !edge_data_equal(&data[0], &annotated) || from[1] || to[1] ||
        !edge_data_zero(&data[1])) {
        fputs("invalid dependency batch changed the graph\n", stderr);
        goto cleanup;
    }

    neighbors[0] = NULL;
    memset(neighbor_data, 0xa5, sizeof(neighbor_data));
    count = 2;
    CUDA_CHECK(cudaGraphNodeGetDependencies_v2(nodes[1], neighbors,
                                               neighbor_data, &count));
    if (count != 1 || neighbors[0] != nodes[0] ||
        !edge_data_equal(&neighbor_data[0], &annotated) ||
        !edge_data_zero(&neighbor_data[1])) {
        fputs("Runtime v2 dependency query did not preserve edge metadata\n", stderr);
        goto cleanup;
    }

    from[0] = (cudaGraphNode_t)(uintptr_t)0x1111;
    to[0] = (cudaGraphNode_t)(uintptr_t)0x2222;
    count = 3;
    if (cudaGraphGetEdges_v2(graph, from, to, NULL, &count) !=
            cudaErrorLossyQuery ||
        from[0] != (cudaGraphNode_t)(uintptr_t)0x1111 ||
        to[0] != (cudaGraphNode_t)(uintptr_t)0x2222 || count != 3) {
        fputs("lossy Runtime v2 graph query did not preserve outputs\n", stderr);
        goto cleanup;
    }
    neighbors[0] = (cudaGraphNode_t)(uintptr_t)0x3333;
    count = 2;
    if (cudaGraphNodeGetDependencies_v2(nodes[1], neighbors, NULL, &count) !=
            cudaErrorLossyQuery ||
        neighbors[0] != (cudaGraphNode_t)(uintptr_t)0x3333 || count != 2) {
        fputs("lossy Runtime v2 dependency query did not preserve outputs\n", stderr);
        goto cleanup;
    }
    neighbors[0] = (cudaGraphNode_t)(uintptr_t)0x4444;
    count = 2;
    if (cudaGraphNodeGetDependentNodes_v2(nodes[0], neighbors, NULL, &count) !=
            cudaErrorLossyQuery ||
        neighbors[0] != (cudaGraphNode_t)(uintptr_t)0x4444 || count != 2) {
        fputs("lossy Runtime v2 dependent-node query did not preserve outputs\n",
              stderr);
        goto cleanup;
    }

    if (cudaGraphRemoveDependencies_v2(graph, &edge_from, &edge_to,
                                       &default_data, 1) != cudaErrorInvalidValue) {
        fputs("Runtime v2 dependency removal ignored edge metadata\n", stderr);
        goto cleanup;
    }
    count = 0;
    CUDA_CHECK(cudaGraphGetEdges(graph, NULL, NULL, &count));
    if (count != 1) {
        fputs("failed exact removal changed the graph\n", stderr);
        goto cleanup;
    }
    CUDA_CHECK(cudaGraphRemoveDependencies_v2(graph, &edge_from, &edge_to,
                                              &annotated, 1));
    count = 0;
    CUDA_CHECK(cudaGraphGetEdges(graph, NULL, NULL, &count));
    if (count != 0) {
        fputs("exact Runtime v2 dependency removal left an edge\n", stderr);
        goto cleanup;
    }

    passed = 1;
    puts("PASS Runtime graph dependency APIs, CUDA 12.3 edge metadata, lossy errors, and atomic updates");

cleanup:
    if (graph)
        (void)cudaGraphDestroy(graph);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (module)
        (void)cuModuleUnload(module);
    if (device_a)
        (void)cudaFree(device_a);
    if (device_b)
        (void)cudaFree(device_b);
    if (device_c)
        (void)cudaFree(device_c);
    return passed ? 0 : 1;
}
