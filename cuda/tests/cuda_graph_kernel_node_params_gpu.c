#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exercise both legacy Driver exports despite CUDA headers' source aliases. */
#ifdef cuGraphAddKernelNode
#undef cuGraphAddKernelNode
#endif
#ifdef cuGraphKernelNodeGetParams
#undef cuGraphKernelNodeGetParams
#endif
#ifdef cuGraphKernelNodeSetParams
#undef cuGraphKernelNodeSetParams
#endif
extern CUresult cuGraphAddKernelNode(
    CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
    const CUDA_KERNEL_NODE_PARAMS_v1 *);
extern CUresult cuGraphKernelNodeGetParams(
    CUgraphNode, CUDA_KERNEL_NODE_PARAMS_v1 *);
extern CUresult cuGraphKernelNodeSetParams(
    CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v1 *);

#define CHECK_DRIVER(call, expected) do { \
    CUresult result_ = (call); \
    if (result_ != (expected)) { \
        fprintf(stderr, "line %d: %s returned %d, expected %d\n", \
                __LINE__, #call, result_, (expected)); \
        exit(1); \
    } \
} while (0)

#define CHECK_RUNTIME(call) do { \
    cudaError_t result_ = (call); \
    if (result_ != cudaSuccess) { \
        fprintf(stderr, "line %d: %s returned %s (%d)\n", __LINE__, #call, \
                cudaGetErrorName(result_), result_); \
        exit(1); \
    } \
} while (0)

#define ASSERT(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: assertion failed: %s\n", \
                __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

enum {
    InputA, InputBOriginal, InputBPointer, InputBPacked,
    SourceGuardBefore, SourceOutput, SourceGuardAfter,
    PointerGuardBefore, PointerOutput, PointerGuardAfter,
    PackedGuardBefore, PackedOutput, PackedGuardAfter,
    DeviceWordCount
};

enum { Threads = 32 };
static const uint32_t Guard = 0xdecafbad;

struct VectorAddPacked {
    CUdeviceptr left;
    CUdeviceptr right;
    CUdeviceptr output;
    unsigned int count;
};

#define VECTOR_ADD_PACKED_BYTES \
    (offsetof(struct VectorAddPacked, count) + sizeof(unsigned int))

static CUdeviceptr device_address(uint32_t *base, size_t index)
{
    return (CUdeviceptr)(uintptr_t)&base[index];
}

static void pointer_params(
    CUDA_KERNEL_NODE_PARAMS_v1 *result, void **arguments,
    CUfunction function, CUdeviceptr *left, CUdeviceptr *right,
    CUdeviceptr *output, unsigned int *count)
{
    arguments[0] = left;
    arguments[1] = right;
    arguments[2] = output;
    arguments[3] = count;
    *result = (CUDA_KERNEL_NODE_PARAMS_v1){
        .func = function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = Threads, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = arguments,
        .extra = NULL
    };
}

static void check_pointer_form(const CUDA_KERNEL_NODE_PARAMS_v1 *params,
                               CUfunction function,
                               CUdeviceptr left, CUdeviceptr right,
                               CUdeviceptr output, unsigned int count)
{
    ASSERT(params->func == function);
    ASSERT(params->kernelParams != NULL);
    ASSERT(params->extra == NULL);
    ASSERT(*(CUdeviceptr *)params->kernelParams[0] == left);
    ASSERT(*(CUdeviceptr *)params->kernelParams[1] == right);
    ASSERT(*(CUdeviceptr *)params->kernelParams[2] == output);
    ASSERT(*(unsigned int *)params->kernelParams[3] == count);
}

static void check_packed_form(const CUDA_KERNEL_NODE_PARAMS_v1 *params,
                              CUfunction function,
                              CUdeviceptr left, CUdeviceptr right,
                              CUdeviceptr output, unsigned int count)
{
    ASSERT(params->func == function);
    ASSERT(params->kernelParams == NULL);
    ASSERT(params->extra != NULL);
    ASSERT(params->extra[0] == CU_LAUNCH_PARAM_BUFFER_POINTER);
    ASSERT(params->extra[1] != NULL);
    ASSERT(params->extra[2] == CU_LAUNCH_PARAM_BUFFER_SIZE);
    ASSERT(params->extra[3] != NULL);
    ASSERT(*(size_t *)params->extra[3] == VECTOR_ADD_PACKED_BYTES);
    ASSERT(params->extra[4] == CU_LAUNCH_PARAM_END);

    const struct VectorAddPacked *packed = params->extra[1];
    ASSERT(packed->left == left);
    ASSERT(packed->right == right);
    ASSERT(packed->output == output);
    ASSERT(packed->count == count);
}

static void assert_guarded_outputs(const uint32_t *result)
{
    ASSERT(result[SourceGuardBefore] == Guard);
    ASSERT(result[SourceGuardAfter] == Guard);
    ASSERT(result[PointerGuardBefore] == Guard);
    ASSERT(result[PointerGuardAfter] == Guard);
    ASSERT(result[PackedGuardBefore] == Guard);
    ASSERT(result[PackedGuardAfter] == Guard);
    ASSERT(result[SourceOutput] == 7);
    ASSERT(result[PointerOutput] == 13);
    ASSERT(result[PackedOutput] == 17);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s vector_add.sm_86.cubin\n", argv[0]);
        return 2;
    }

    uint32_t host[DeviceWordCount] = {0};
    host[InputA] = 3;
    host[InputBOriginal] = 4;
    host[InputBPointer] = 10;
    host[InputBPacked] = 14;
    host[SourceGuardBefore] = Guard;
    host[SourceGuardAfter] = Guard;
    host[PointerGuardBefore] = Guard;
    host[PointerGuardAfter] = Guard;
    host[PackedGuardBefore] = Guard;
    host[PackedGuardAfter] = Guard;

    uint32_t *device = NULL;
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUgraph graph = NULL, clone = NULL;
    CUgraphNode node = NULL, clone_node = NULL;
    CUgraphExec original_exec = NULL, pointer_exec = NULL;
    CUgraphExec packed_exec = NULL, clone_exec = NULL;
    CUstream stream = NULL;

    CHECK_RUNTIME(cudaMalloc((void **)&device, sizeof(host)));
    CHECK_RUNTIME(cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice));
    CHECK_DRIVER(cuModuleLoad(&module, argv[1]), CUDA_SUCCESS);
    CHECK_DRIVER(cuModuleGetFunction(&function, module, "vector_add"), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_DRIVER(cuGraphCreate(&graph, 0), CUDA_SUCCESS);

    CUdeviceptr left = device_address(device, InputA);
    CUdeviceptr right = device_address(device, InputBOriginal);
    CUdeviceptr output = device_address(device, SourceOutput);
    unsigned int count = 1;
    void *add_arguments[4];
    CUDA_KERNEL_NODE_PARAMS_v1 add;
    pointer_params(&add, add_arguments, function,
                   &left, &right, &output, &count);
    CHECK_DRIVER(cuGraphAddKernelNode(&node, graph, NULL, 0, &add), CUDA_SUCCESS);

    /* Add must own the initial pointer table and values. */
    left = right = output = 0;
    count = 0;
    CUDA_KERNEL_NODE_PARAMS_v1 source_query;
    CHECK_DRIVER(cuGraphKernelNodeGetParams(node, &source_query), CUDA_SUCCESS);
    check_pointer_form(&source_query, function,
                       device_address(device, InputA),
                       device_address(device, InputBOriginal),
                       device_address(device, SourceOutput), 1);

    CHECK_DRIVER(cuGraphClone(&clone, graph), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphNodeFindInClone(&clone_node, node, clone), CUDA_SUCCESS);
    ASSERT(clone_node != NULL);
    CHECK_DRIVER(cuGraphInstantiateWithFlags(&original_exec, graph, 0), CUDA_SUCCESS);

    /* First update uses pointer form and legacy v1. Mutating caller storage
     * after SetParams must not change the graph-owned copy. */
    CUdeviceptr pointer_left = device_address(device, InputA);
    CUdeviceptr pointer_right = device_address(device, InputBPointer);
    CUdeviceptr pointer_output = device_address(device, PointerOutput);
    unsigned int pointer_count = 1;
    void *pointer_arguments[4];
    CUDA_KERNEL_NODE_PARAMS_v1 pointer_set;
    pointer_params(&pointer_set, pointer_arguments, function,
                   &pointer_left, &pointer_right,
                   &pointer_output, &pointer_count);
    CHECK_DRIVER(cuGraphKernelNodeSetParams(node, &pointer_set), CUDA_SUCCESS);
    pointer_left = pointer_right = pointer_output = 0;
    pointer_count = 0;
    CHECK_DRIVER(cuGraphKernelNodeGetParams(node, &source_query), CUDA_SUCCESS);
    check_pointer_form(&source_query, function,
                       device_address(device, InputA),
                       device_address(device, InputBPointer),
                       device_address(device, PointerOutput), 1);

    CUDA_KERNEL_NODE_PARAMS_v2 pointer_query_v2;
    CHECK_DRIVER(cuGraphKernelNodeGetParams_v2(node, &pointer_query_v2),
                 CUDA_SUCCESS);
    ASSERT(pointer_query_v2.func == function);
    ASSERT(pointer_query_v2.kernelParams != NULL && pointer_query_v2.extra == NULL);
    ASSERT(*(CUdeviceptr *)pointer_query_v2.kernelParams[2] ==
           device_address(device, PointerOutput));

    CHECK_DRIVER(cuGraphInstantiateWithFlags(&pointer_exec, graph, 0), CUDA_SUCCESS);

    /* Second update uses packed form and v2. The getter must return a canonical
     * graph-owned packed list whose values survive caller-buffer mutation. */
    struct VectorAddPacked packed = {
        device_address(device, InputA),
        device_address(device, InputBPacked),
        device_address(device, PackedOutput),
        1
    };
    size_t packed_bytes = VECTOR_ADD_PACKED_BYTES;
    void *extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, &packed,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &packed_bytes,
        CU_LAUNCH_PARAM_END
    };
    CUDA_KERNEL_NODE_PARAMS_v2 packed_set = {
        .func = function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = Threads, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = 0,
        .kernelParams = NULL,
        .extra = extra,
        .kern = NULL,
        .ctx = NULL
    };
    CHECK_DRIVER(cuGraphKernelNodeSetParams_v2(node, &packed_set), CUDA_SUCCESS);
    memset(&packed, 0, sizeof(packed));
    extra[1] = NULL;
    packed_bytes = 0;

    CUDA_KERNEL_NODE_PARAMS_v1 packed_query;
    CHECK_DRIVER(cuGraphKernelNodeGetParams(node, &packed_query), CUDA_SUCCESS);
    check_packed_form(&packed_query, function,
                      device_address(device, InputA),
                      device_address(device, InputBPacked),
                      device_address(device, PackedOutput), 1);
    CUDA_KERNEL_NODE_PARAMS_v2 packed_query_v2;
    CHECK_DRIVER(cuGraphKernelNodeGetParams_v2(node, &packed_query_v2),
                 CUDA_SUCCESS);
    ASSERT(packed_query_v2.func == function);
    check_packed_form((const CUDA_KERNEL_NODE_PARAMS_v1 *)&packed_query_v2,
                      function,
                      device_address(device, InputA),
                      device_address(device, InputBPacked),
                      device_address(device, PackedOutput), 1);

    CHECK_DRIVER(cuGraphInstantiateWithFlags(&packed_exec, graph, 0), CUDA_SUCCESS);

    /* Source edits must not rewrite the clone or an earlier executable. */
    CUDA_KERNEL_NODE_PARAMS_v1 clone_query;
    CHECK_DRIVER(cuGraphKernelNodeGetParams(clone_node, &clone_query), CUDA_SUCCESS);
    check_pointer_form(&clone_query, function,
                       device_address(device, InputA),
                       device_address(device, InputBOriginal),
                       device_address(device, SourceOutput), 1);
    CHECK_DRIVER(cuGraphInstantiateWithFlags(&clone_exec, clone, 0), CUDA_SUCCESS);

    CHECK_DRIVER(cuGraphLaunch(original_exec, stream), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphLaunch(pointer_exec, stream), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphLaunch(packed_exec, stream), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphLaunch(clone_exec, stream), CUDA_SUCCESS);
    CHECK_DRIVER(cuStreamSynchronize(stream), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    assert_guarded_outputs(host);

    CHECK_DRIVER(cuGraphExecDestroy(clone_exec), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphExecDestroy(packed_exec), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphExecDestroy(pointer_exec), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphExecDestroy(original_exec), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphDestroy(clone), CUDA_SUCCESS);
    CHECK_DRIVER(cuGraphDestroy(graph), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaStreamDestroy(stream));
    CHECK_DRIVER(cuModuleUnload(module), CUDA_SUCCESS);
    CHECK_RUNTIME(cudaFree(device));

    puts("PASS Driver graph kernel v1/v2 get/set pointer and packed forms, clone/exec isolation, replay values, and guards");
    return 0;
}
