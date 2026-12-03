#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdio.h>
#include <stdlib.h>

#define CHECK_RUNTIME(call) do { \
    cudaError_t actual_ = (call); \
    if (actual_ != cudaSuccess) { \
        fprintf(stderr, "line %d: %s returned %s (%d)\n", __LINE__, #call, \
                cudaGetErrorName(actual_), actual_); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define CHECK_DRIVER(call, expected) do { \
    CUresult actual_ = (call); \
    if (actual_ != (expected)) { \
        fprintf(stderr, "line %d: %s returned %d, expected %d\n", \
                __LINE__, #call, actual_, (expected)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define ASSERT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: assertion failed: %s\n", \
                __LINE__, #condition); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static void check_record_update(cudaStream_t producer, cudaStream_t consumer)
{
    cudaEvent_t original_first, original_second, updated, complete;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaGraphNode_t first, second;
    cudaEvent_t observed = NULL;

    CHECK_RUNTIME(cudaEventCreate(&original_first));
    CHECK_RUNTIME(cudaEventCreate(&original_second));
    CHECK_RUNTIME(cudaEventCreate(&updated));
    CHECK_RUNTIME(cudaEventCreate(&complete));
    CHECK_RUNTIME(cudaGraphCreate(&graph, 0));
    CHECK_RUNTIME(cudaGraphAddEventRecordNode(&first, graph, NULL, 0,
                                              original_first));
    CHECK_RUNTIME(cudaGraphAddEventRecordNode(&second, graph, NULL, 0,
                                              original_second));
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&exec, graph, 0));

    /* The first launch snapshots the original event nodes. Later setter calls
     * must only affect a future launch of this executable graph. */
    CHECK_RUNTIME(cudaGraphLaunch(exec, producer));
    CHECK_RUNTIME(cudaStreamWaitEvent(consumer, original_second, 0));

    /* Keep the executable's original ordering, then shift the source index of
     * `second`. An exec setter must still find that original node by handle. */
    CHECK_RUNTIME(cudaGraphDestroyNode(first));
    CHECK_RUNTIME(cudaGraphExecEventRecordNodeSetEvent(exec, second, updated));
    CHECK_DRIVER(cuGraphExecEventRecordNodeSetEvent(
                     (CUgraphExec)exec, (CUgraphNode)second, (CUevent)updated),
                 CUDA_SUCCESS);
    CHECK_RUNTIME(cudaGraphEventRecordNodeGetEvent(second, &observed));
    ASSERT(observed == original_second);
    ASSERT(cudaGraphExecEventRecordNodeSetEvent(exec, first, updated) ==
           cudaErrorInvalidValue);
    CHECK_RUNTIME(cudaGraphDestroy(graph));

    /* A correct update no longer depends on the source event. Destroy it after
     * the first launch has queued it but before the updated executable replays. */
    CHECK_RUNTIME(cudaEventDestroy(original_second));
    CHECK_RUNTIME(cudaGraphLaunch(exec, producer));
    CHECK_RUNTIME(cudaStreamWaitEvent(consumer, updated, 0));
    CHECK_RUNTIME(cudaEventRecord(complete, consumer));

    /* Graph/event tokens may be freed after their work has been enqueued; the
     * cross-stream wait keeps only the recorded submission dependency. */
    CHECK_RUNTIME(cudaGraphExecDestroy(exec));
    CHECK_RUNTIME(cudaEventDestroy(original_first));
    CHECK_RUNTIME(cudaEventDestroy(updated));
    CHECK_RUNTIME(cudaEventSynchronize(complete));
    CHECK_RUNTIME(cudaStreamSynchronize(producer));
    CHECK_RUNTIME(cudaEventDestroy(complete));
}

static void check_wait_update(cudaStream_t producer, cudaStream_t consumer)
{
    cudaEvent_t original_first, original_second, updated, complete;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaGraphNode_t first, second;
    cudaEvent_t observed = NULL;

    CHECK_RUNTIME(cudaEventCreate(&original_first));
    CHECK_RUNTIME(cudaEventCreate(&original_second));
    CHECK_RUNTIME(cudaEventCreate(&updated));
    CHECK_RUNTIME(cudaEventCreate(&complete));
    CHECK_RUNTIME(cudaEventRecord(original_first, producer));
    CHECK_RUNTIME(cudaEventRecord(updated, producer));
    CHECK_RUNTIME(cudaEventRecord(original_second, producer));
    CHECK_RUNTIME(cudaGraphCreate(&graph, 0));
    CHECK_RUNTIME(cudaGraphAddEventWaitNode(&first, graph, NULL, 0,
                                             original_first));
    CHECK_RUNTIME(cudaGraphAddEventWaitNode(&second, graph, NULL, 0,
                                             original_second));
    CHECK_RUNTIME(cudaGraphInstantiateWithFlags(&exec, graph, 0));

    /* Queue the original wait-node events before changing the executable. */
    CHECK_RUNTIME(cudaGraphLaunch(exec, consumer));
    CHECK_RUNTIME(cudaGraphDestroyNode(first));
    CHECK_DRIVER(cuGraphExecEventWaitNodeSetEvent(
                     (CUgraphExec)exec, (CUgraphNode)second,
                     (CUevent)updated), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaGraphExecEventWaitNodeSetEvent(exec, second, updated));
    CHECK_RUNTIME(cudaGraphEventWaitNodeGetEvent(second, &observed));
    ASSERT(observed == original_second);
    ASSERT(cuGraphExecEventWaitNodeSetEvent(
               (CUgraphExec)exec, (CUgraphNode)first, (CUevent)updated) ==
           CUDA_ERROR_INVALID_VALUE);
    CHECK_RUNTIME(cudaGraphDestroy(graph));
    CHECK_RUNTIME(cudaEventDestroy(original_second));

    CHECK_RUNTIME(cudaEventRecord(updated, producer));
    CHECK_RUNTIME(cudaGraphLaunch(exec, consumer));
    CHECK_RUNTIME(cudaEventRecord(complete, consumer));
    CHECK_RUNTIME(cudaGraphExecDestroy(exec));
    CHECK_RUNTIME(cudaEventDestroy(original_first));
    CHECK_RUNTIME(cudaEventDestroy(updated));
    CHECK_RUNTIME(cudaEventSynchronize(complete));
    CHECK_RUNTIME(cudaStreamSynchronize(producer));
    CHECK_RUNTIME(cudaStreamSynchronize(consumer));
    CHECK_RUNTIME(cudaEventDestroy(complete));
}

int main(void)
{
    cudaStream_t producer, consumer;
    CHECK_RUNTIME(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    CHECK_RUNTIME(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    check_record_update(producer, consumer);
    check_wait_update(producer, consumer);
    CHECK_RUNTIME(cudaStreamDestroy(consumer));
    CHECK_RUNTIME(cudaStreamDestroy(producer));
    puts("PASS GraphExec event setters preserve node mapping and queued cross-stream event lifetime");
    return 0;
}
