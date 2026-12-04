#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdatomic.h>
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
#define DR(call) do { \
    CUresult result = (call); \
    if (result != CUDA_SUCCESS) { \
        const char *name = NULL; \
        (void)cuGetErrorName(result, &name); \
        fprintf(stderr, "line %d: %s returned %s (%d)\n", __LINE__, #call, \
                name ? name : "unknown", result); \
        exit(1); \
    } \
} while (0)

enum {
    TransferWords = 16,
    DevicePattern = 0x2a,
    CallbackPattern = 0x7b
};

static const size_t transfer_bytes = TransferWords * sizeof(uint32_t);

struct capture_observation {
    uint32_t *device_readback;
    uint32_t *callback_input;
    atomic_uint calls;
    atomic_uint mismatches;
};

static void captured_host_function(void *opaque)
{
    struct capture_observation *observation = opaque;
    for (size_t i = 0; i < TransferWords; ++i) {
        if (observation->device_readback[i] != 0x2a2a2a2au)
            atomic_fetch_add_explicit(&observation->mismatches, 1,
                                      memory_order_relaxed);
        observation->callback_input[i] = 0x7b000000u + (uint32_t)i;
    }
    atomic_fetch_add_explicit(&observation->calls, 1, memory_order_release);
}

static void check_launch_host_func_capture(cudaStream_t stream)
{
    uint32_t *device = NULL;
    uint32_t *pinned_readback = NULL;
    uint32_t *pinned_result = NULL;
    RT(cudaMalloc((void **)&device, transfer_bytes));
    RT(cudaMallocHost((void **)&pinned_readback, transfer_bytes));
    RT(cudaMallocHost((void **)&pinned_result, transfer_bytes));

    for (size_t i = 0; i < TransferWords; ++i) {
        pinned_readback[i] = 0xdead0000u + (uint32_t)i;
        pinned_result[i] = 0xbeef0000u + (uint32_t)i;
    }
    struct capture_observation observation = {
        .device_readback = pinned_readback,
        .callback_input = pinned_readback
    };

    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemsetAsync(device, DevicePattern, transfer_bytes, stream));
    RT(cudaMemcpyAsync(pinned_readback, device, transfer_bytes,
                       cudaMemcpyDeviceToHost, stream));
    RT(cudaLaunchHostFunc(stream, captured_host_function, &observation));
    RT(cudaMemcpyAsync(device, pinned_readback, transfer_bytes,
                       cudaMemcpyHostToDevice, stream));
    RT(cudaMemcpyAsync(pinned_result, device, transfer_bytes,
                       cudaMemcpyDeviceToHost, stream));
    cudaGraph_t graph = NULL;
    RT(cudaStreamEndCapture(stream, &graph));

    ASSERT(atomic_load_explicit(&observation.calls, memory_order_acquire) == 0);
    ASSERT(atomic_load_explicit(&observation.mismatches, memory_order_relaxed) == 0);
    for (size_t i = 0; i < TransferWords; ++i) {
        ASSERT(pinned_readback[i] == 0xdead0000u + (uint32_t)i);
        ASSERT(pinned_result[i] == 0xbeef0000u + (uint32_t)i);
    }

    cudaGraphExec_t exec = NULL;
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    ASSERT(atomic_load_explicit(&observation.calls, memory_order_acquire) == 0);
    for (unsigned int replay = 1; replay <= 2; ++replay) {
        RT(cudaGraphLaunch(exec, stream));
        RT(cudaStreamSynchronize(stream));
        ASSERT(atomic_load_explicit(&observation.calls, memory_order_acquire) == replay);
        ASSERT(atomic_load_explicit(&observation.mismatches, memory_order_relaxed) == 0);
        for (size_t i = 0; i < TransferWords; ++i)
            ASSERT(pinned_result[i] == 0x7b000000u + (uint32_t)i);
    }

    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    RT(cudaFreeHost(pinned_result));
    RT(cudaFreeHost(pinned_readback));
    RT(cudaFree(device));
    puts("PASS cudaLaunchHostFunc capture: pinned DtoH visibility, callback HtoD/DtoH ordering, deferred execution and one call per replay");
}

struct callback_counter {
    atomic_uint calls;
};

static void runtime_callback_a(void *opaque)
{
    struct callback_counter *counter = opaque;
    atomic_fetch_add_explicit(&counter->calls, 1, memory_order_relaxed);
}

static void runtime_callback_b(void *opaque)
{
    struct callback_counter *counter = opaque;
    atomic_fetch_add_explicit(&counter->calls, 1, memory_order_relaxed);
}

static void check_runtime_host_node(cudaStream_t stream)
{
    struct callback_counter initial = {0}, updated = {0}, exec_override = {0};
    struct cudaHostNodeParams initial_params = {
        .fn = runtime_callback_a,
        .userData = &initial
    };
    struct cudaHostNodeParams updated_params = {
        .fn = runtime_callback_b,
        .userData = &updated
    };
    struct cudaHostNodeParams exec_params = {
        .fn = runtime_callback_a,
        .userData = &exec_override
    };
    cudaGraph_t graph = NULL, clone = NULL;
    cudaGraphNode_t predecessor = NULL, node = NULL;
    cudaGraphNode_t clone_predecessor = NULL, clone_node = NULL;
    cudaGraphExec_t source_exec = NULL, clone_exec = NULL;

    RT(cudaGraphCreate(&graph, 0));
    RT(cudaGraphAddEmptyNode(&predecessor, graph, NULL, 0));
    RT(cudaGraphAddHostNode(&node, graph, &predecessor, 1, &initial_params));
    struct cudaHostNodeParams queried = {0};
    RT(cudaGraphHostNodeGetParams(node, &queried));
    ASSERT(queried.fn == runtime_callback_a && queried.userData == &initial);

    RT(cudaGraphHostNodeSetParams(node, &updated_params));
    RT(cudaGraphHostNodeGetParams(node, &queried));
    ASSERT(queried.fn == runtime_callback_b && queried.userData == &updated);

    RT(cudaGraphClone(&clone, graph));
    RT(cudaGraphNodeFindInClone(&clone_predecessor, predecessor, clone));
    enum cudaGraphNodeType runtime_clone_type;
    RT(cudaGraphNodeGetType(clone_predecessor, &runtime_clone_type));
    ASSERT(runtime_clone_type == cudaGraphNodeTypeEmpty);
    RT(cudaGraphNodeFindInClone(&clone_node, node, clone));
    RT(cudaGraphHostNodeGetParams(clone_node, &queried));
    ASSERT(queried.fn == runtime_callback_b && queried.userData == &updated);
    RT(cudaGraphInstantiateWithFlags(&source_exec, graph, 0));
    RT(cudaGraphInstantiateWithFlags(&clone_exec, clone, 0));
    RT(cudaGraphExecHostNodeSetParams(clone_exec, clone_node, &exec_params));

    /* Executable and source-graph edits retain independent snapshots. */
    RT(cudaGraphHostNodeGetParams(node, &queried));
    ASSERT(queried.fn == runtime_callback_b && queried.userData == &updated);
    struct cudaGraphNodeParams generic = {0};
    generic.type = cudaGraphNodeTypeHost;
    generic.host.fn = initial_params.fn;
    generic.host.userData = initial_params.userData;
    RT(cudaGraphNodeSetParams(node, &generic));
    RT(cudaGraphHostNodeGetParams(node, &queried));
    ASSERT(queried.fn == runtime_callback_a && queried.userData == &initial);
    RT(cudaGraphHostNodeGetParams(clone_node, &queried));
    ASSERT(queried.fn == runtime_callback_b && queried.userData == &updated);

    ASSERT(atomic_load_explicit(&initial.calls, memory_order_relaxed) == 0);
    ASSERT(atomic_load_explicit(&updated.calls, memory_order_relaxed) == 0);
    ASSERT(atomic_load_explicit(&exec_override.calls, memory_order_relaxed) == 0);
    RT(cudaGraphLaunch(source_exec, stream));
    RT(cudaGraphLaunch(clone_exec, stream));
    RT(cudaStreamSynchronize(stream));
    ASSERT(atomic_load_explicit(&initial.calls, memory_order_relaxed) == 0);
    ASSERT(atomic_load_explicit(&updated.calls, memory_order_relaxed) == 1);
    ASSERT(atomic_load_explicit(&exec_override.calls, memory_order_relaxed) == 1);

    RT(cudaGraphExecDestroy(clone_exec));
    RT(cudaGraphExecDestroy(source_exec));
    RT(cudaGraphDestroy(clone));
    RT(cudaGraphDestroy(graph));
    puts("PASS Runtime host node Add/Get/Set, generic updates, clone lookup and executable snapshots");
}

static void check_driver_host_node(void)
{
    struct callback_counter initial = {0}, updated = {0}, exec_override = {0};
    CUDA_HOST_NODE_PARAMS initial_params = {
        .fn = runtime_callback_a,
        .userData = &initial
    };
    CUDA_HOST_NODE_PARAMS updated_params = {
        .fn = runtime_callback_b,
        .userData = &updated
    };
    CUDA_HOST_NODE_PARAMS exec_params = {
        .fn = runtime_callback_a,
        .userData = &exec_override
    };
    CUgraph graph = NULL, clone = NULL;
    CUgraphNode predecessor = NULL, node = NULL;
    CUgraphNode clone_predecessor = NULL, clone_node = NULL;
    CUgraphExec source_exec = NULL, clone_exec = NULL;

    DR(cuGraphCreate(&graph, 0));
    DR(cuGraphAddEmptyNode(&predecessor, graph, NULL, 0));
    DR(cuGraphAddHostNode(&node, graph, &predecessor, 1, &initial_params));
    CUDA_HOST_NODE_PARAMS queried = {0};
    DR(cuGraphHostNodeGetParams(node, &queried));
    ASSERT(queried.fn == runtime_callback_a && queried.userData == &initial);

    DR(cuGraphHostNodeSetParams(node, &updated_params));
    DR(cuGraphHostNodeGetParams(node, &queried));
    ASSERT(queried.fn == runtime_callback_b && queried.userData == &updated);

    DR(cuGraphClone(&clone, graph));
    DR(cuGraphNodeFindInClone(&clone_predecessor, predecessor, clone));
    CUgraphNodeType driver_clone_type;
    DR(cuGraphNodeGetType(clone_predecessor, &driver_clone_type));
    ASSERT(driver_clone_type == CU_GRAPH_NODE_TYPE_EMPTY);
    DR(cuGraphNodeFindInClone(&clone_node, node, clone));
    DR(cuGraphHostNodeGetParams(clone_node, &queried));
    ASSERT(queried.fn == runtime_callback_b && queried.userData == &updated);
    DR(cuGraphInstantiateWithFlags(&source_exec, graph, 0));
    DR(cuGraphInstantiateWithFlags(&clone_exec, clone, 0));
    DR(cuGraphExecHostNodeSetParams(clone_exec, clone_node, &exec_params));

    DR(cuGraphHostNodeGetParams(node, &queried));
    ASSERT(queried.fn == runtime_callback_b && queried.userData == &updated);
    DR(cuGraphHostNodeGetParams(clone_node, &queried));
    ASSERT(queried.fn == runtime_callback_b && queried.userData == &updated);

    ASSERT(atomic_load_explicit(&initial.calls, memory_order_relaxed) == 0);
    ASSERT(atomic_load_explicit(&updated.calls, memory_order_relaxed) == 0);
    ASSERT(atomic_load_explicit(&exec_override.calls, memory_order_relaxed) == 0);
    DR(cuGraphLaunch(source_exec, NULL));
    DR(cuGraphLaunch(clone_exec, NULL));
    DR(cuStreamSynchronize(NULL));
    ASSERT(atomic_load_explicit(&initial.calls, memory_order_relaxed) == 0);
    ASSERT(atomic_load_explicit(&updated.calls, memory_order_relaxed) == 1);
    ASSERT(atomic_load_explicit(&exec_override.calls, memory_order_relaxed) == 1);

    DR(cuGraphExecDestroy(clone_exec));
    DR(cuGraphExecDestroy(source_exec));
    DR(cuGraphDestroy(clone));
    DR(cuGraphDestroy(graph));
    puts("PASS Driver host node Add/Get/Set, clone lookup, executable override and source graph preservation");
}

int main(void)
{
    RT(cudaSetDevice(0));
    DR(cuInit(0));

    cudaStream_t stream = NULL;
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check_launch_host_func_capture(stream);
    check_runtime_host_node(stream);
    RT(cudaStreamDestroy(stream));
    check_driver_host_node();
    puts("PASS CUDA Graph host node GPU regression");
    return 0;
}
