#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define REQUIRE(test) do { \
    if (!(test)) { \
        fprintf(stderr, "line %d: %s failed\n", __LINE__, #test); \
        return 1; \
    } \
} while (0)

static void ref_fill(unsigned char *data, size_t offset, size_t pitch,
                     size_t width, size_t height, size_t size, uint32_t value)
{
    for (size_t row = 0; row < height; ++row)
        for (size_t column = 0; column < width; ++column)
            for (size_t byte = 0; byte < size; ++byte)
                data[offset + row * pitch + column * size + byte] =
                    (unsigned char)(value >> (byte * 8));
}

static int resolver_has_memset_updates(void)
{
    void *entry = NULL;
    CUdriverProcAddressQueryResult query = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (cuGetProcAddress("cuGraphAddMemsetNode", &entry, 10000, 0, &query) !=
            CUDA_SUCCESS || query != CU_GET_PROC_ADDRESS_SUCCESS || !entry)
        return 0;
    if (cuGetProcAddress("cuGraphMemsetNodeSetParams", &entry, 10000, 0,
                         &query) != CUDA_SUCCESS ||
        query != CU_GET_PROC_ADDRESS_SUCCESS || !entry)
        return 0;
    if (cuGetProcAddress("cuGraphExecMemsetNodeSetParams", &entry, 10010, 0,
                         &query) != CUDA_SUCCESS ||
        query != CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT || entry)
        return 0;
    return cuGetProcAddress("cuGraphExecMemsetNodeSetParams", &entry, 10020, 0,
                             &query) == CUDA_SUCCESS &&
           query == CU_GET_PROC_ADDRESS_SUCCESS && entry;
}

int main(void)
{
    cudaGraph_t graph = NULL, other = NULL;
    cudaGraphExec_t exec = NULL, edited = NULL;
    cudaGraphNode_t second = NULL, foreign = NULL;
    CUgraphNode first = NULL;
    CUcontext context = NULL;
    cudaStream_t stream = NULL;
    void *memory = NULL, *replacement = NULL, *pooled = NULL;
    unsigned char host[128], expected[128];
    memset(expected, 0xc7, sizeof(expected));
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    REQUIRE(resolver_has_memset_updates());
    REQUIRE(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context);
    REQUIRE(cudaMalloc(&memory, sizeof(host)) == cudaSuccess);
    REQUIRE(cudaMalloc(&replacement, sizeof(host)) == cudaSuccess);
    REQUIRE(cudaMemset(memory, 0xc7, sizeof(host)) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(cudaGraphCreate(&graph, 0) == cudaSuccess);
    REQUIRE(cudaGraphCreate(&other, 0) == cudaSuccess);
    cudaGraphNode_t roots[2] = {(cudaGraphNode_t)(uintptr_t)1, NULL};
    size_t root_count = 1;
    REQUIRE(cudaGraphGetRootNodes(graph, roots, &root_count) == cudaSuccess);
    REQUIRE(root_count == 0 && !roots[0]);
    REQUIRE(cudaGraphAddEmptyNode(&foreign, other, NULL, 0) == cudaSuccess);

    CUDA_MEMSET_NODE_PARAMS first_params = {
        .dst = (CUdeviceptr)(uintptr_t)memory + 2, .pitch = 14,
        .value = 0x1234, .elementSize = 2, .width = 5, .height = 3,
    };
    REQUIRE(cuGraphAddMemsetNode(&first, (CUgraph)graph,
                NULL, 0, &first_params, NULL) == CUDA_ERROR_INVALID_CONTEXT);
    REQUIRE(first == NULL);
    REQUIRE(cuGraphAddMemsetNode(&first, (CUgraph)graph,
                NULL, 0, &first_params, context) == CUDA_SUCCESS);
    CUDA_MEMSET_NODE_PARAMS found = {0};
    REQUIRE(cuGraphMemsetNodeGetParams(first, &found) == CUDA_SUCCESS);
    REQUIRE(found.dst == first_params.dst && found.pitch == 14 &&
            found.value == 0x1234 && found.elementSize == 2 &&
            found.width == 5 && found.height == 3);

    struct cudaMemsetParams second_params = {
        .dst = (unsigned char *)memory + 64, .pitch = 20,
        .value = 0x12345678, .elementSize = 4, .width = 3, .height = 2,
    };
    REQUIRE(cudaGraphAddMemsetNode(&second, graph, &foreign, 1,
                &second_params) == cudaErrorInvalidValue);
    REQUIRE(second == NULL);
    cudaGraphNode_t dependency = (cudaGraphNode_t)first;
    struct cudaMemsetParams invalid = second_params;
    invalid.pitch = 13;
    REQUIRE(cudaGraphAddMemsetNode(&second, graph, &dependency, 1,
                &invalid) == cudaErrorInvalidValue);
    REQUIRE(second == NULL);
    REQUIRE(cudaGraphAddMemsetNode(&second, graph, &dependency, 1,
                &second_params) == cudaSuccess);
    struct cudaMemsetParams reported = {0};
    REQUIRE(cudaGraphMemsetNodeGetParams(second, &reported) == cudaSuccess);
    REQUIRE(reported.dst == second_params.dst && reported.pitch == 20 &&
            reported.value == 0x12345678 && reported.elementSize == 4 &&
            reported.width == 3 && reported.height == 2);

    size_t count = 2;
    cudaGraphNode_t from[2], to[2];
    REQUIRE(cudaGraphGetEdges(graph, from, to, &count) == cudaSuccess);
    REQUIRE(count == 1 && from[0] == dependency && to[0] == second);
    root_count = 2;
    REQUIRE(cuGraphGetRootNodes((CUgraph)graph, roots, &root_count) == CUDA_SUCCESS);
    REQUIRE(root_count == 1 && roots[0] == dependency && !roots[1]);
    REQUIRE(cudaGraphRemoveDependencies(graph, from, to, count) == cudaSuccess);
    REQUIRE(cudaGraphGetRootNodes(graph, NULL, &root_count) == cudaSuccess);
    REQUIRE(root_count == 2);
    roots[1] = foreign;
    root_count = 1;
    REQUIRE(cudaGraphGetRootNodes(graph, roots, &root_count) == cudaSuccess);
    REQUIRE(root_count == 1 && roots[0] == dependency && roots[1] == foreign);
    REQUIRE(cudaGraphAddDependencies(graph, from, to, count) == cudaSuccess);
    root_count = 0;
    REQUIRE(cudaGraphGetRootNodes(graph, NULL, &root_count) == cudaSuccess);
    REQUIRE(root_count == 1);
    REQUIRE(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

    first_params.value = 0xabcd;
    first_params.width = 4;
    REQUIRE(cuGraphMemsetNodeSetParams(first, &first_params) == CUDA_SUCCESS);
    second_params.value = 0x11223344;
    REQUIRE(cudaGraphMemsetNodeSetParams(second, &second_params) == cudaSuccess);
    REQUIRE(cudaGraphInstantiate(&edited, graph, 0) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(replacement, 0xc7, sizeof(host), stream) == cudaSuccess);
    REQUIRE(cudaMallocAsync(&pooled, sizeof(host), stream) == cudaSuccess);
    REQUIRE(cudaGraphLaunch(exec, stream) == cudaSuccess);

    /* Change addresses to a distinct ordinary device allocation. The queued
     * launch and the source graph keep their original parameter snapshots. */
    CUDA_MEMSET_NODE_PARAMS exec_first = found;
    exec_first.dst = (CUdeviceptr)(uintptr_t)replacement + 2;
    exec_first.value = 0x55aa;
    REQUIRE(cuGraphExecMemsetNodeSetParams((CUgraphExec)exec, first, &exec_first,
                                           context) == CUDA_SUCCESS);
    struct cudaMemsetParams exec_second = reported;
    exec_second.dst = (unsigned char *)pooled + 64;
    REQUIRE(cudaGraphExecMemsetNodeSetParams(exec, second, &exec_second) ==
            cudaErrorInvalidValue);
    exec_second.dst = (unsigned char *)replacement + 64;
    exec_second.value = 0xdeadbeef;
    REQUIRE(cudaGraphExecMemsetNodeSetParams(exec, second, &exec_second) ==
            cudaSuccess);
    invalid = exec_second;
    invalid.width = 2;
    REQUIRE(cudaGraphExecMemsetNodeSetParams(exec, second, &invalid) ==
            cudaErrorInvalidValue);
    REQUIRE(cudaGraphLaunch(exec, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaMemcpy(host, memory, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess);
    ref_fill(expected, 2, 14, 5, 3, 2, 0x1234);
    ref_fill(expected, 64, 20, 3, 2, 4, 0x12345678);
    REQUIRE(memcmp(host, expected, sizeof(host)) == 0);
    REQUIRE(cudaMemcpy(host, replacement, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess);
    memset(expected, 0xc7, sizeof(expected));
    ref_fill(expected, 2, 14, 5, 3, 2, 0x55aa);
    ref_fill(expected, 64, 20, 3, 2, 4, 0xdeadbeef);
    REQUIRE(memcmp(host, expected, sizeof(host)) == 0);

    REQUIRE(cudaMemsetAsync(memory, 0xc7, sizeof(host), stream) == cudaSuccess);
    REQUIRE(cudaGraphLaunch(edited, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaMemcpy(host, memory, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess);
    memset(expected, 0xc7, sizeof(expected));
    ref_fill(expected, 2, 14, 4, 3, 2, 0xabcd);
    ref_fill(expected, 64, 20, 3, 2, 4, 0x11223344);
    REQUIRE(memcmp(host, expected, sizeof(host)) == 0);
    REQUIRE(cudaFreeAsync(pooled, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaGraphExecDestroy(edited) == cudaSuccess);
    REQUIRE(cudaGraphExecDestroy(exec) == cudaSuccess);
    REQUIRE(cudaGraphDestroy(graph) == cudaSuccess);

    /* A linear fill can change the element type and width. The snapshot
     * retains the allocation kind even after the original pointer is freed. */
    struct cudaMemsetParams linear = {
        .dst = memory, .pitch = 0, .value = 0x29,
        .elementSize = 1, .width = 8, .height = 1,
    };
    REQUIRE(cudaGraphAddMemsetNode(&second, other, &foreign, 1, &linear) ==
            cudaSuccess);
    REQUIRE(cudaGraphInstantiate(&exec, other, 0) == cudaSuccess);
    REQUIRE(cudaFree(memory) == cudaSuccess);
    linear.dst = (unsigned char *)replacement + 8;
    linear.elementSize = 4;
    linear.width = 7;
    linear.value = 0x789abcde;
    REQUIRE(cudaGraphExecMemsetNodeSetParams(exec, second, &linear) == cudaSuccess);
    REQUIRE(cudaGraphDestroyNode(second) == cudaSuccess);
    REQUIRE(cudaGraphExecMemsetNodeSetParams(exec, second, &linear) ==
            cudaErrorInvalidValue);
    REQUIRE(cudaMemsetAsync(replacement, 0xc7, sizeof(host), stream) == cudaSuccess);
    REQUIRE(cudaGraphLaunch(exec, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaMemcpy(host, replacement, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess);
    memset(expected, 0xc7, sizeof(expected));
    ref_fill(expected, 8, 0, 7, 1, 4, 0x789abcde);
    REQUIRE(memcmp(host, expected, sizeof(host)) == 0);
    REQUIRE(cudaGraphExecDestroy(exec) == cudaSuccess);
    REQUIRE(cudaGraphDestroy(other) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
    REQUIRE(cudaFree(replacement) == cudaSuccess);
    puts("PASS Driver and Runtime typed graph memset creation, snapshot edits, executable updates and guards");
    puts("PASS Driver and Runtime graph roots after dependency removal and restoration");
    return 0;
}
