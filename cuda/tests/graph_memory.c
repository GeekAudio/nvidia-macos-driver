#include <cuda.h>
#include <cuda_runtime_api.h>

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(CUDA_MEM_ALLOC_NODE_PARAMS) == 120, "CUDA Driver graph allocation ABI");
_Static_assert(sizeof(struct cudaMemAllocNodeParams) == 120, "CUDA Runtime graph allocation ABI");
_Static_assert(offsetof(struct cudaMemAllocNodeParams, dptr) == 112, "graph allocation pointer offset");

#define CHECK(call, expected) do { \
    int status = (call); \
    if (status != (expected)) { \
        fprintf(stderr, "%s returned %d, expected %d\n", #call, status, (int)(expected)); \
        exit(1); \
    } \
} while (0)
#define RT(call) CHECK(call, cudaSuccess)
#define DR(call) CHECK(call, CUDA_SUCCESS)

enum { Bytes = 4096 };

static uint64_t graph_bytes(enum cudaGraphMemAttributeType attr)
{
    uint64_t bytes = UINT64_MAX;
    RT(cudaDeviceGetGraphMemAttribute(0, attr, &bytes));
    return bytes;
}

static void check_trimmed(void)
{
    RT(cudaDeviceSynchronize());
    RT(cudaDeviceGraphMemTrim(0));
    assert(graph_bytes(cudaGraphMemAttrUsedMemCurrent) == 0);
    assert(graph_bytes(cudaGraphMemAttrReservedMemCurrent) == 0);
}

static void captured_graph(cudaStream_t a, cudaStream_t b)
{
    unsigned char *input, *output;
    RT(cudaMallocHost((void **)&input, Bytes));
    RT(cudaMallocHost((void **)&output, Bytes));
    cudaEvent_t ready, copied;
    RT(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    RT(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
    cudaMemPool_t pool;
    struct cudaMemPoolProps props = {
        .allocType = cudaMemAllocationTypePinned,
        .location = { cudaMemLocationTypeDevice, 0 }
    };
    RT(cudaMemPoolCreate(&pool, &props));
    RT(cudaStreamBeginCapture(a, cudaStreamCaptureModeGlobal));
    void *pointer;
    RT(cudaMallocFromPoolAsync(&pointer, Bytes, pool, a));
    CHECK(cudaMemsetAsync(pointer, 0xff, Bytes, b), cudaErrorInvalidDevicePointer);
    RT(cudaMemcpyAsync(pointer, input, Bytes, cudaMemcpyHostToDevice, a));
    RT(cudaEventRecord(ready, a));
    RT(cudaStreamWaitEvent(b, ready, 0));
    RT(cudaMemsetAsync(pointer, 0xa6, 16, b));
    RT(cudaMemcpyAsync(output, pointer, Bytes, cudaMemcpyDeviceToHost, b));
    RT(cudaEventRecord(copied, b));
    RT(cudaStreamWaitEvent(a, copied, 0));
    RT(cudaFreeAsync(pointer, a));
    cudaGraph_t graph;
    RT(cudaStreamEndCapture(a, &graph));

    size_t count = 5;
    cudaGraphNode_t nodes[5];
    RT(cudaGraphGetNodes(graph, nodes, &count));
    assert(count == 5);
    enum cudaGraphNodeType type;
    RT(cudaGraphNodeGetType(nodes[0], &type));
    assert(type == cudaGraphNodeTypeMemAlloc);
    RT(cudaGraphNodeGetType(nodes[4], &type));
    assert(type == cudaGraphNodeTypeMemFree);
    CUDA_MEM_ALLOC_NODE_PARAMS driver_params;
    DR(cuGraphMemAllocNodeGetParams(nodes[0], &driver_params));
    assert(driver_params.bytesize == Bytes && driver_params.dptr == (uintptr_t)pointer);
    void *freed;
    RT(cudaGraphMemFreeNodeGetParams(nodes[4], &freed));
    assert(freed == pointer);
    assert(graph_bytes(cudaGraphMemAttrUsedMemCurrent) == 0);
    uint64_t pool_reserved = UINT64_MAX;
    RT(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &pool_reserved));
    assert(pool_reserved == 0);
    RT(cudaMemPoolDestroy(pool));

    cudaGraphExec_t exec, duplicate;
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    CHECK(cudaGraphInstantiateWithFlags(&duplicate, graph, 0), cudaErrorNotSupported);
    assert(!duplicate);
    RT(cudaGraphDestroy(graph));
    for (unsigned run = 0; run < 2; ++run) {
        for (unsigned i = 0; i < Bytes; ++i)
            input[i] = (unsigned char)(i * 43 + run * 29);
        memset(output, 0, Bytes);
        RT(cudaGraphLaunch(exec, run ? b : a));
        RT(cudaStreamSynchronize(run ? b : a));
        for (unsigned i = 0; i < Bytes; ++i)
            assert(output[i] == (i < 16 ? 0xa6 : input[i]));
    }
    assert(graph_bytes(cudaGraphMemAttrReservedMemCurrent) >= Bytes);
    RT(cudaDeviceGraphMemTrim(0));
    assert(graph_bytes(cudaGraphMemAttrReservedMemCurrent) >= Bytes);
    RT(cudaGraphExecDestroy(exec));
    RT(cudaEventDestroy(copied));
    RT(cudaEventDestroy(ready));
    RT(cudaFreeHost(output));
    RT(cudaFreeHost(input));
    check_trimmed();
}

static void explicit_graph(cudaStream_t stream, unsigned long long flags)
{
    cudaGraph_t producer, consumer;
    RT(cudaGraphCreate(&producer, 0));
    RT(cudaGraphCreate(&consumer, 0));
    struct cudaMemAccessDesc access = { { cudaMemLocationTypeDevice, 0 },
                                       cudaMemAccessFlagsProtReadWrite };
    struct cudaMemAllocNodeParams params = {
        .poolProps = { .allocType = cudaMemAllocationTypePinned,
                       .location = { cudaMemLocationTypeDevice, 0 } },
        .accessDescs = &access, .accessDescCount = 1, .bytesize = Bytes
    };
    cudaGraphNode_t alloc, release;
    RT(cudaGraphAddMemAllocNode(&alloc, producer, NULL, 0, &params));
    assert(params.dptr);
    access.flags = cudaMemAccessFlagsProtNone;
    struct cudaMemAllocNodeParams query;
    RT(cudaGraphMemAllocNodeGetParams(alloc, &query));
    assert(query.dptr == params.dptr && query.bytesize == Bytes &&
           query.accessDescCount == 1 &&
           query.accessDescs[0].flags == cudaMemAccessFlagsProtReadWrite);
    DR(cuGraphAddMemFreeNode(&release, consumer, NULL, 0, (uintptr_t)params.dptr));
    CUdeviceptr address;
    DR(cuGraphMemFreeNodeGetParams(release, &address));
    assert(address == (uintptr_t)params.dptr);

    cudaGraphExec_t allocate, free;
    RT(cudaGraphInstantiateWithFlags(&allocate, producer, flags));
    RT(cudaGraphInstantiateWithFlags(&free, consumer, 0));
    RT(cudaGraphDestroy(producer));
    RT(cudaGraphDestroy(consumer));
    CHECK(cudaGraphLaunch(free, stream), cudaErrorInvalidValue);
    RT(cudaGraphLaunch(allocate, stream));
    if (flags) {
        RT(cudaGraphLaunch(allocate, stream));
    } else {
        CHECK(cudaGraphLaunch(allocate, stream), cudaErrorInvalidValue);
    }
    assert(graph_bytes(cudaGraphMemAttrUsedMemCurrent) == Bytes);
    RT(cudaGraphExecDestroy(allocate));

    unsigned char *output;
    RT(cudaMallocHost((void **)&output, Bytes));
    RT(cudaMemsetAsync(params.dptr, 0x71, Bytes, stream));
    RT(cudaMemcpyAsync(output, params.dptr, Bytes, cudaMemcpyDeviceToHost, stream));
    RT(cudaGraphLaunch(free, stream));
    CHECK(cudaMemsetAsync(params.dptr, 0x80, Bytes, stream), cudaErrorInvalidDevicePointer);
    RT(cudaGraphExecDestroy(free));
    RT(cudaStreamSynchronize(stream));
    for (unsigned i = 0; i < Bytes; ++i)
        assert(output[i] == 0x71);
    RT(cudaFreeHost(output));
    assert(graph_bytes(cudaGraphMemAttrUsedMemHigh) >= Bytes);
    uint64_t zero = 0;
    DR(cuDeviceSetGraphMemAttribute(0, CU_GRAPH_MEM_ATTR_USED_MEM_HIGH, &zero));
    assert(graph_bytes(cudaGraphMemAttrUsedMemHigh) == 0);
    check_trimmed();
}

static void invalid_capture_and_launch(cudaStream_t stream)
{
    void *ordinary, *captured;
    RT(cudaMalloc(&ordinary, Bytes));
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    RT(cudaMallocAsync(&captured, Bytes, stream));
    CHECK(cudaFreeAsync(ordinary, stream), cudaErrorStreamCaptureUnsupported);
    cudaGraph_t graph = NULL;
    CHECK(cudaStreamEndCapture(stream, &graph), cudaErrorStreamCaptureInvalidated);
    assert(graph == NULL);
    assert(graph_bytes(cudaGraphMemAttrReservedMemCurrent) == 0);
    RT(cudaFree(ordinary));

    void *host;
    RT(cudaMallocHost(&host, Bytes));
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    RT(cudaMallocAsync(&captured, Bytes, stream));
    RT(cudaMemcpyAsync(captured, host, Bytes, cudaMemcpyHostToDevice, stream));
    RT(cudaFreeAsync(captured, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec;
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    RT(cudaGraphDestroy(graph));
    RT(cudaFreeHost(host));
    CHECK(cudaGraphLaunch(exec, stream), cudaErrorInvalidValue);
    assert(graph_bytes(cudaGraphMemAttrUsedMemCurrent) == 0);
    RT(cudaGraphExecDestroy(exec));
    check_trimmed();
}

int main(void)
{
    cudaStream_t a, b;
    RT(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    RT(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    captured_graph(a, b);
    explicit_graph(a, 0);
    explicit_graph(a, cudaGraphInstantiateFlagAutoFreeOnLaunch);
    invalid_capture_and_launch(a);
    RT(cudaStreamDestroy(b));
    RT(cudaStreamDestroy(a));
    puts("PASS CUDA Graph allocation, free, cross-stream replay and lifetimes, 16384 GPU bytes");
    return 0;
}
