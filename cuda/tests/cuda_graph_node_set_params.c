#include "../cuda_subset.h"
#include "../include/cuda_runtime_api.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static cudaGraph_t capture_fill(cudaStream_t stream, void *destination,
                                size_t bytes, unsigned char first,
                                int has_second, unsigned char second)
{
    cudaGraph_t graph = NULL;
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemsetAsync(destination, first, bytes, stream));
    if (has_second)
        RT(cudaMemsetAsync(destination, second, bytes, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    return graph;
}

static void expect_fill(void *device_buffer, size_t bytes, unsigned char expected)
{
    unsigned char actual[64];
    ASSERT(bytes <= sizeof(actual));
    RT(cudaMemcpy(actual, device_buffer, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < bytes; ++i)
        ASSERT(actual[i] == expected);
}

int main(void)
{
    const size_t bytes = 32;
    const unsigned char original_value = 0x18;
    const unsigned char replacement_first = 0x44;
    const unsigned char replacement_value = 0x7b;
    void *device_buffer = NULL;
    cudaStream_t stream = NULL;
    cudaGraph_t original = NULL, replacement = NULL, parent = NULL;
    cudaGraph_t embedded_after = NULL;
    cudaGraphExec_t before = NULL, after = NULL;
    cudaGraphNode_t child_node = NULL;
    size_t count = 0;
    void *address = NULL;
    CUdriverProcAddressQueryResult proc_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;

    RT(cudaMalloc(&device_buffer, bytes));
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    original = capture_fill(stream, device_buffer, bytes, original_value, 0, 0);
    replacement = capture_fill(stream, device_buffer, bytes, replacement_first,
                               1, replacement_value);
    RT(cudaGraphGetNodes(original, NULL, &count));
    ASSERT(count == 1);
    RT(cudaGraphGetNodes(replacement, NULL, &count));
    ASSERT(count == 2);

    RT(cudaGraphCreate(&parent, 0));
    RT(cudaGraphAddChildGraphNode(&child_node, parent, NULL, 0, original));
    RT(cudaGraphDestroy(original));
    original = NULL;
    RT(cudaGraphInstantiateWithFlags(&before, parent, 0));

    DR(cuGetProcAddress("cuGraphNodeSetParams", &address, 12030,
                        CU_GET_PROC_ADDRESS_DEFAULT, &proc_status));
    ASSERT(address && proc_status == CU_GET_PROC_ADDRESS_SUCCESS);

    struct cudaGraphNodeParams params = {0};
    params.type = cudaGraphNodeTypeGraph;
    params.graph.graph = replacement;
    params.graph.ownership = cudaGraphChildGraphOwnershipClone;

    struct cudaGraphNodeParams invalid = params;
    invalid.reserved0[0] = 1;
    ASSERT(cudaGraphNodeSetParams(child_node, &invalid) == cudaErrorInvalidValue);
    invalid = params;
    invalid.reserved2 = 1;
    ASSERT(cuGraphNodeSetParams((CUgraphNode)child_node,
                                (CUgraphNodeParams *)&invalid) == CUDA_ERROR_INVALID_VALUE);
    invalid = params;
    invalid.graph.ownership = cudaGraphChildGraphOwnershipMove;
    ASSERT(cuGraphNodeSetParams((CUgraphNode)child_node,
                                (CUgraphNodeParams *)&invalid) == CUDA_ERROR_NOT_SUPPORTED);
    invalid = params;
    invalid.type = cudaGraphNodeTypeEmpty;
    ASSERT(cudaGraphNodeSetParams(child_node, &invalid) == cudaErrorInvalidValue);

    /* This is a source graph update. The existing executable must keep its
     * original one-node child snapshot, while a later executable sees the
     * replacement's two-node topology and copied parameters. */
    RT(cudaGraphNodeSetParams(child_node, &params));
    RT(cudaGraphChildGraphNodeGetGraph(child_node, &embedded_after));
    RT(cudaGraphGetNodes(embedded_after, NULL, &count));
    ASSERT(count == 2);
    RT(cudaGraphDestroy(replacement));
    replacement = NULL;
    count = 0;
    RT(cudaGraphGetNodes(embedded_after, NULL, &count));
    ASSERT(count == 2);
    RT(cudaGraphInstantiateWithFlags(&after, parent, 0));

    RT(cudaGraphDestroy(parent));
    parent = NULL;
    RT(cudaMemset(device_buffer, 0, bytes));
    RT(cudaGraphLaunch(before, stream));
    RT(cudaStreamSynchronize(stream));
    expect_fill(device_buffer, bytes, original_value);

    RT(cudaMemset(device_buffer, 0, bytes));
    RT(cudaGraphLaunch(after, stream));
    RT(cudaStreamSynchronize(stream));
    expect_fill(device_buffer, bytes, replacement_value);

    RT(cudaGraphExecDestroy(before));
    before = NULL;
    RT(cudaGraphExecDestroy(after));
    after = NULL;
    RT(cudaStreamDestroy(stream));
    RT(cudaFree(device_buffer));

    puts("PASS CUDA child graph source parameter update and exec snapshot retention");
    return 0;
}
