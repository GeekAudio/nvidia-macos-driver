#include "../cuda_graph_internal.h"
#include "../cuda_user_object.h"
#include "../runtime_internal.h"

#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

_Static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v1) == 56,
               "local v1 kernel graph params ABI size");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v1, extra) == 48,
               "local v1 packed extra ABI offset");
_Static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v2) == 72,
               "local v2 kernel graph params ABI size");
_Static_assert(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, ctx) == 64,
               "local v2 graph context ABI offset");

#ifdef cuGraphAddKernelNode
#undef cuGraphAddKernelNode
#endif
#ifdef cuGraphKernelNodeGetParams
#undef cuGraphKernelNodeGetParams
#endif
#ifdef cuGraphKernelNodeSetParams
#undef cuGraphKernelNodeSetParams
#endif

static CUcontext fixture_context = (CUcontext)(uintptr_t)0x5a;
static uintptr_t next_handle = 0x100;
static uint64_t fixture_submission;
static cudaError_t fixture_runtime_last_error;
static CUfunction fixture_kernel_function = (CUfunction)(uintptr_t)0x5f00;
static CUkernel fixture_kernel = (CUkernel)(uintptr_t)0x5f01;
static int fixture_kernel_identity;
static unsigned int fixture_kernel_launches;
static uint32_t fixture_kernel_value0;
static uint64_t fixture_kernel_value1;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t ready;
    bool called;
    int payload;
} CallbackProbe;

static int check(bool condition, const char *label)
{
    if (condition)
        return 1;
    fprintf(stderr, "FAIL: %s\n", label);
    return 0;
}

static void init_probe(CallbackProbe *probe)
{
    *probe = (CallbackProbe){.payload = 73};
    pthread_mutex_init(&probe->lock, NULL);
    pthread_cond_init(&probe->ready, NULL);
}

static void destroy_probe(void *data)
{
    CallbackProbe *probe = data;
    pthread_mutex_lock(&probe->lock);
    probe->called = true;
    pthread_cond_signal(&probe->ready);
    pthread_mutex_unlock(&probe->lock);
}

static bool wait_for_probe(CallbackProbe *probe)
{
    struct timespec deadline;
    if (clock_gettime(CLOCK_REALTIME, &deadline) != 0)
        return false;
    deadline.tv_sec += 5;
    pthread_mutex_lock(&probe->lock);
    while (!probe->called) {
        if (pthread_cond_timedwait(&probe->ready, &probe->lock, &deadline) != 0) {
            pthread_mutex_unlock(&probe->lock);
            return false;
        }
    }
    bool valid = probe->payload == 73;
    pthread_mutex_unlock(&probe->lock);
    return valid;
}

static bool probe_called(CallbackProbe *probe)
{
    pthread_mutex_lock(&probe->lock);
    bool called = probe->called;
    pthread_mutex_unlock(&probe->lock);
    return called;
}

static void destroy_probe_sync(CallbackProbe *probe)
{
    pthread_cond_destroy(&probe->ready);
    pthread_mutex_destroy(&probe->lock);
}

static CUuserObject create_object(CallbackProbe *probe)
{
    CUuserObject object = NULL;
    if (cuUserObjectCreate(&object, probe, destroy_probe, 1,
                           CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) != CUDA_SUCCESS)
        return NULL;
    return object;
}

static int test_graph_retain_release(void)
{
    int passed = 1;
    CallbackProbe probe;
    init_probe(&probe);
    CUuserObject object = create_object(&probe);
    CUgraph graph = NULL;
    passed &= check(object != NULL, "create object for graph retain/release");
    passed &= check(cuGraphCreate(&graph, 0) == CUDA_SUCCESS,
                    "create graph without a GPU context");
    passed &= check(cuGraphRetainUserObject(graph, object, 2, 0) == CUDA_SUCCESS,
                    "graph retains a multiplicity of two");
    passed &= check(cuGraphReleaseUserObject(graph, object, 3) ==
                        CUDA_ERROR_INVALID_VALUE,
                    "graph release rejects association underflow");
    passed &= check(cuGraphRetainUserObject(graph, object, 1, 2) ==
                        CUDA_ERROR_INVALID_VALUE,
                    "graph retain rejects unknown flag bits");
    passed &= check(cuGraphReleaseUserObject(graph, object, 2) == CUDA_SUCCESS,
                    "graph releases exact association multiplicity");
    passed &= check(cuUserObjectRelease(object, 1) == CUDA_SUCCESS,
                    "caller releases independent reference");
    passed &= check(cuGraphDestroy(graph) == CUDA_SUCCESS,
                    "destroy graph after explicit reference release");
    passed &= check(wait_for_probe(&probe), "graph release dispatches destructor");
    destroy_probe_sync(&probe);
    return passed;
}

static int test_clone_exec_child_update(void)
{
    int passed = 1;
    CallbackProbe old_probe, new_probe;
    init_probe(&old_probe);
    init_probe(&new_probe);
    CUuserObject old_object = create_object(&old_probe);
    CUuserObject new_object = create_object(&new_probe);
    CUgraph old_child = NULL, parent = NULL, parent_clone = NULL, candidate = NULL;
    CUgraphExec exec = NULL;
    CUgraphNode child_node = NULL;

    passed &= check(old_object && new_object, "create child snapshot objects");
    passed &= check(cuGraphCreate(&old_child, 0) == CUDA_SUCCESS &&
                    cuGraphRetainUserObject(old_child, old_object, 1,
                                            CU_GRAPH_USER_OBJECT_MOVE) == CUDA_SUCCESS,
                    "move old object reference into source child graph");
    passed &= check(cuGraphCreate(&parent, 0) == CUDA_SUCCESS &&
                    cuGraphAddChildGraphNode(&child_node, parent, NULL, 0,
                                             old_child) == CUDA_SUCCESS,
                    "parent graph snapshots child and its references");
    passed &= check(cuGraphClone(&parent_clone, parent) == CUDA_SUCCESS,
                    "graph clone copies nested user-object references");
    passed &= check(cuGraphDestroy(old_child) == CUDA_SUCCESS,
                    "source child can be destroyed after child-node snapshot");
    passed &= check(cuGraphInstantiateWithFlags(&exec, parent, 0) == CUDA_SUCCESS,
                    "instantiate recursively snapshots child references");

    fixture_submission = 100;
    passed &= check(cuGraphLaunch(exec, NULL) == CUDA_SUCCESS,
                    "launch snapshot records deferred object lease");

    passed &= check(cuGraphCreate(&candidate, 0) == CUDA_SUCCESS &&
                    cuGraphRetainUserObject(candidate, new_object, 1,
                                            CU_GRAPH_USER_OBJECT_MOVE) == CUDA_SUCCESS,
                    "move replacement object into candidate child graph");
    passed &= check(cuGraphExecChildGraphNodeSetParams(exec, child_node,
                                                       candidate) == CUDA_SUCCESS,
                    "replace child graph snapshot");
    passed &= check(cuGraphDestroy(candidate) == CUDA_SUCCESS,
                    "destroy replacement source graph after snapshot");
    candidate = NULL;
    passed &= check(cuGraphDestroy(parent) == CUDA_SUCCESS,
                    "destroy source parent graph after instantiation");
    parent = NULL;
    passed &= check(cuGraphDestroy(parent_clone) == CUDA_SUCCESS,
                    "destroy cloned parent graph");
    parent_clone = NULL;
    passed &= check(!probe_called(&old_probe),
                    "queued launch lease keeps replaced object alive");
    passed &= check(!probe_called(&new_probe),
                    "replacement exec snapshot keeps new object alive");

    nvk_graph_reap_user_object_leases(fixture_context, 99);
    passed &= check(!probe_called(&old_probe),
                    "old object survives before launch serial completes");
    nvk_graph_reap_user_object_leases(fixture_context, 100);
    passed &= check(wait_for_probe(&old_probe),
                    "old object is released at launch completion serial");

    passed &= check(cuGraphExecDestroy(exec) == CUDA_SUCCESS,
                    "destroy exec and release replacement snapshot");
    exec = NULL;
    passed &= check(wait_for_probe(&new_probe),
                    "replacement object is released with exec snapshot");
    destroy_probe_sync(&old_probe);
    destroy_probe_sync(&new_probe);
    return passed;
}

static int test_exec_update_and_failed_update(void)
{
    int passed = 1;
    CallbackProbe old_probe, new_probe, failed_probe;
    init_probe(&old_probe);
    init_probe(&new_probe);
    init_probe(&failed_probe);
    CUuserObject old_object = create_object(&old_probe);
    CUuserObject new_object = create_object(&new_probe);
    CUuserObject failed_object = create_object(&failed_probe);
    CUgraph original = NULL, replacement = NULL, incompatible = NULL;
    CUgraphExec exec = NULL;
    CUgraphExecUpdateResultInfo info;

    passed &= check(cuGraphCreate(&original, 0) == CUDA_SUCCESS &&
                    cuGraphRetainUserObject(original, old_object, 1,
                                            CU_GRAPH_USER_OBJECT_MOVE) == CUDA_SUCCESS,
                    "original graph owns old exec reference");
    passed &= check(cuGraphInstantiateWithFlags(&exec, original, 0) == CUDA_SUCCESS,
                    "instantiate original user-object graph");
    passed &= check(cuGraphCreate(&replacement, 0) == CUDA_SUCCESS &&
                    cuGraphRetainUserObject(replacement, new_object, 1,
                                            CU_GRAPH_USER_OBJECT_MOVE) == CUDA_SUCCESS,
                    "replacement graph owns new reference");
    passed &= check(cuGraphExecUpdate_v2(exec, replacement, &info) == CUDA_SUCCESS &&
                    info.result == CU_GRAPH_EXEC_UPDATE_SUCCESS,
                    "successful exec update replaces object references");

    passed &= check(cuGraphCreate(&incompatible, 0) == CUDA_SUCCESS &&
                    cuGraphRetainUserObject(incompatible, failed_object, 1,
                                            CU_GRAPH_USER_OBJECT_MOVE) == CUDA_SUCCESS,
                    "incompatible graph owns failure-case reference");
    CUgraphNode empty_node = NULL;
    passed &= check(cuGraphAddEmptyNode(&empty_node, incompatible, NULL, 0) ==
                        CUDA_SUCCESS,
                    "make candidate topology incompatible");
    passed &= check(cuGraphExecUpdate_v2(exec, incompatible, &info) != CUDA_SUCCESS &&
                    info.result == CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED,
                    "failed exec update reports topology change");

    passed &= check(cuGraphDestroy(original) == CUDA_SUCCESS,
                    "destroy original source after update");
    original = NULL;
    passed &= check(wait_for_probe(&old_probe),
                    "successful update releases old exec reference");
    passed &= check(cuGraphDestroy(incompatible) == CUDA_SUCCESS,
                    "destroy failed candidate source graph");
    incompatible = NULL;
    passed &= check(wait_for_probe(&failed_probe),
                    "failed update did not retain candidate object");
    passed &= check(!probe_called(&new_probe),
                    "failed update left successful replacement installed");
    passed &= check(cuGraphDestroy(replacement) == CUDA_SUCCESS,
                    "destroy successful replacement source graph");
    replacement = NULL;
    passed &= check(cuGraphExecDestroy(exec) == CUDA_SUCCESS,
                    "destroy updated exec");
    exec = NULL;
    passed &= check(wait_for_probe(&new_probe),
                    "updated exec releases replacement object");
    destroy_probe_sync(&old_probe);
    destroy_probe_sync(&new_probe);
    destroy_probe_sync(&failed_probe);
    return passed;
}

static int test_runtime_user_object_wrappers(void)
{
    int passed = 1;
    CallbackProbe moved_probe, caller_probe;
    init_probe(&moved_probe);
    init_probe(&caller_probe);

    cudaUserObject_t moved_object = NULL;
    cudaGraph_t graph = NULL;
    passed &= check(cudaUserObjectCreate(&moved_object, &moved_probe,
                                        destroy_probe, 1,
                                        cudaUserObjectNoDestructorSync) ==
                        cudaSuccess,
                    "Runtime creates user object");
    passed &= check(cuGraphCreate((CUgraph *)&graph, 0) == CUDA_SUCCESS,
                    "create graph for Runtime wrapper host fixture");
    passed &= check(cudaGraphRetainUserObject(graph, moved_object, 1,
                                              cudaGraphUserObjectMove) ==
                        cudaSuccess,
                    "Runtime graph moves caller-owned reference");
    passed &= check(cudaUserObjectRelease(moved_object, 1) ==
                        cudaErrorInvalidValue &&
                    fixture_runtime_last_error == cudaErrorInvalidValue,
                    "Runtime maps rejected moved-reference release");
    passed &= check(!probe_called(&moved_probe),
                    "Runtime graph keeps moved object alive");
    passed &= check(cudaGraphReleaseUserObject(graph, moved_object, 1) ==
                        cudaSuccess,
                    "Runtime releases graph-owned reference");
    passed &= check(wait_for_probe(&moved_probe),
                    "Runtime graph release asynchronously destroys moved object");
    passed &= check(cudaGraphReleaseUserObject(graph, moved_object, 1) ==
                        cudaErrorInvalidValue &&
                    fixture_runtime_last_error == cudaErrorInvalidValue,
                    "Runtime maps missing graph reference to invalid value");
    passed &= check(cuGraphDestroy((CUgraph)graph) == CUDA_SUCCESS,
                    "destroy Runtime wrapper graph in host fixture");

    cudaUserObject_t caller_object = NULL;
    passed &= check(cudaUserObjectCreate(&caller_object, &caller_probe,
                                         destroy_probe, 1,
                                         cudaUserObjectNoDestructorSync) ==
                        cudaSuccess,
                    "Runtime creates caller-owned reference");
    passed &= check(cudaUserObjectRetain(caller_object, 2) == cudaSuccess,
                    "Runtime retain adds caller references");
    passed &= check(cudaUserObjectRelease(caller_object, 2) == cudaSuccess &&
                    !probe_called(&caller_probe),
                    "Runtime release removes only requested caller references");
    passed &= check(cudaUserObjectRelease(caller_object, 1) == cudaSuccess,
                    "Runtime releases final caller reference");
    passed &= check(wait_for_probe(&caller_probe),
                    "Runtime caller release asynchronously destroys object");

    destroy_probe_sync(&moved_probe);
    destroy_probe_sync(&caller_probe);
    return passed;
}

static int test_graph_add_kernel_node(void)
{
    int passed = 1;
    CUgraph graph = NULL;
    CUgraphExec executable = NULL;
    CUgraphNode node = NULL;
    const uint32_t original0 = UINT32_C(0x1234abcd);
    const uint64_t original1 = UINT64_C(0x0123456789abcdef);
    uint32_t value0 = original0;
    uint64_t value1 = original1;
    void *arguments[] = { &value0, &value1 };
    const CUDA_KERNEL_NODE_PARAMS_v1 params = {
        .func = fixture_kernel_function,
        .gridDimX = 2, .gridDimY = 3, .gridDimZ = 1,
        .blockDimX = 4, .blockDimY = 5, .blockDimZ = 6,
        .kernelParams = arguments
    };
    passed &= check(cuGraphCreate(&graph, 0) == CUDA_SUCCESS,
                    "create graph for explicit kernel node");
    passed &= check(cuGraphAddKernelNode(&node, graph, NULL, 0, &params) ==
                        CUDA_SUCCESS && node != NULL,
                    "Driver v1 adds function-backed kernel node");
    value0 = 0;
    value1 = 0;
    CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
    passed &= check(cuGraphNodeGetType(node, &type) == CUDA_SUCCESS &&
                        type == CU_GRAPH_NODE_TYPE_KERNEL,
                    "Driver kernel node has kernel type");
    size_t node_count = 0;
    passed &= check(cuGraphGetNodes(graph, NULL, &node_count) == CUDA_SUCCESS &&
                        node_count == 1,
                    "Driver kernel node is appended once");

    CUDA_KERNEL_NODE_PARAMS_v1 rejected_params = params;
    CUgraphNode failed_add = (CUgraphNode)(uintptr_t)0x5f03;
    rejected_params.extra = (void **)(uintptr_t)0x5f04;
    passed &= check(cuGraphAddKernelNode(&failed_add, graph, NULL, 0,
                                         &rejected_params) ==
                        CUDA_ERROR_INVALID_VALUE && failed_add == NULL,
                    "Driver rejects simultaneous kernelParams and extra before mutation");
    rejected_params = params;
    rejected_params.gridDimX = 0;
    failed_add = (CUgraphNode)(uintptr_t)0x5f03;
    passed &= check(cuGraphAddKernelNode(&failed_add, graph, NULL, 0,
                                         &rejected_params) ==
                        CUDA_ERROR_INVALID_VALUE && failed_add == NULL,
                    "Driver rejects zero grid dimensions before mutation");
    rejected_params = params;
    rejected_params.kernelParams = NULL;
    failed_add = (CUgraphNode)(uintptr_t)0x5f03;
    passed &= check(cuGraphAddKernelNode(&failed_add, graph, NULL, 0,
                                         &rejected_params) ==
                        CUDA_ERROR_INVALID_VALUE && failed_add == NULL,
                    "Driver rejects missing parameters before mutation");
    const CUgraphNode unrelated_dependency = (CUgraphNode)(uintptr_t)0x5f05;
    failed_add = (CUgraphNode)(uintptr_t)0x5f03;
    passed &= check(cuGraphAddKernelNode(&failed_add, graph,
                                         &unrelated_dependency, 1, &params) ==
                        CUDA_ERROR_INVALID_VALUE && failed_add == NULL,
                    "Driver rejects dependency handles outside the graph");
    node_count = 0;
    passed &= check(cuGraphGetNodes(graph, NULL, &node_count) == CUDA_SUCCESS &&
                        node_count == 1,
                    "rejected kernel additions leave graph topology unchanged");

    fixture_kernel_launches = 0;
    fixture_kernel_value0 = 0;
    fixture_kernel_value1 = 0;
    passed &= check(cuGraphInstantiateWithFlags(&executable, graph, 0) ==
                        CUDA_SUCCESS,
                    "instantiate explicit kernel node");
    passed &= check(cuGraphLaunch(executable, NULL) == CUDA_SUCCESS &&
                        fixture_kernel_launches == 2 &&
                        fixture_kernel_value0 == original0 &&
                        fixture_kernel_value1 == original1,
                    "kernel node owns a deep copy of parameter values");
    passed &= check(cuGraphExecDestroy(executable) == CUDA_SUCCESS,
                    "destroy explicit kernel executable");
    executable = NULL;

    CUDA_KERNEL_NODE_PARAMS_v2 params_v2 = {
        .kern = fixture_kernel,
        .ctx = fixture_context,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .kernelParams = arguments
    };
    node = NULL;
    passed &= check(cuGraphAddKernelNode_v2(&node, graph, NULL, 0,
                                             &params_v2) == CUDA_SUCCESS &&
                        node != NULL,
                    "Driver v2 resolves CUkernel in current context");

    params_v2.ctx = (CUcontext)(uintptr_t)0x5f02;
    CUgraphNode rejected = (CUgraphNode)(uintptr_t)0x5f03;
    passed &= check(cuGraphAddKernelNode_v2(&rejected, graph, NULL, 0,
                                             &params_v2) ==
                        CUDA_ERROR_INVALID_CONTEXT && rejected == NULL,
                    "Driver v2 rejects mismatched CUkernel context");
    params_v2.func = fixture_kernel_function;
    params_v2.ctx = (CUcontext)(uintptr_t)0x5f02;
    passed &= check(cuGraphAddKernelNode_v2(&node, graph, NULL, 0,
                                             &params_v2) == CUDA_SUCCESS,
                    "Driver v2 ignores ctx when func is supplied");

    passed &= check(cuGraphDestroy(graph) == CUDA_SUCCESS,
                    "destroy explicit kernel graph");
    return passed;
}

static void pack_kernel_arguments(unsigned char buffer[16], uint32_t value0,
                                  uint64_t value1)
{
    memset(buffer, 0, 16);
    memcpy(buffer, &value0, sizeof(value0));
    memcpy(buffer + 8, &value1, sizeof(value1));
}

static int check_invalid_packed_add(CUgraph graph,
                                    const CUDA_KERNEL_NODE_PARAMS_v1 *source,
                                    void **extra, const char *label)
{
    CUDA_KERNEL_NODE_PARAMS_v1 params = *source;
    params.extra = extra;
    CUgraphNode node = (CUgraphNode)(uintptr_t)0x5f03;
    return check(cuGraphAddKernelNode(&node, graph, NULL, 0, &params) ==
                     CUDA_ERROR_INVALID_VALUE && node == NULL,
                 label);
}

static int test_graph_packed_kernel_arguments(void)
{
    int passed = 1;
    const uint32_t v1_value0 = UINT32_C(0x13579bdf);
    const uint64_t v1_value1 = UINT64_C(0x1029384756abcdef);
    unsigned char v1_buffer[32];
    unsigned char replacement_buffer[16];
    pack_kernel_arguments(v1_buffer, v1_value0, v1_value1);
    memset(v1_buffer + 16, 0xa5, sizeof(v1_buffer) - 16);
    pack_kernel_arguments(replacement_buffer, 0, 0);
    size_t v1_size = sizeof(v1_buffer);
    size_t replacement_size = sizeof(replacement_buffer);
    size_t short_size = 12;
    void *v1_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, v1_buffer,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &v1_size,
        CU_LAUNCH_PARAM_END
    };
    void *short_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, v1_buffer,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &short_size,
        CU_LAUNCH_PARAM_END
    };
    void *overflow_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, (void *)(UINTPTR_MAX - 7u),
        CU_LAUNCH_PARAM_BUFFER_SIZE, &v1_size,
        CU_LAUNCH_PARAM_END
    };
    void *duplicate_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, v1_buffer,
        CU_LAUNCH_PARAM_BUFFER_POINTER, v1_buffer,
        CU_LAUNCH_PARAM_END
    };
    void *unknown_extra[] = {
        (void *)(uintptr_t)3, v1_buffer, CU_LAUNCH_PARAM_END
    };
    void *missing_size_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, v1_buffer, CU_LAUNCH_PARAM_END
    };
    void *unterminated_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, v1_buffer,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &v1_size,
        CU_LAUNCH_PARAM_BUFFER_POINTER
    };
    const CUDA_KERNEL_NODE_PARAMS_v1 v1_params = {
        .func = fixture_kernel_function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .kernelParams = NULL,
        .extra = v1_extra
    };
    CUgraph graph = NULL;
    CUgraphExec executable = NULL;
    CUgraphNode node = NULL;
    passed &= check(cuGraphCreate(&graph, 0) == CUDA_SUCCESS,
                    "create graph for packed v1 kernel parameters");

    passed &= check_invalid_packed_add(
        graph, &v1_params, short_extra,
        "reject packed buffer shorter than parameter metadata");
    passed &= check_invalid_packed_add(
        graph, &v1_params, overflow_extra,
        "reject packed buffer that crosses the address-space limit");
    passed &= check_invalid_packed_add(
        graph, &v1_params, duplicate_extra,
        "reject duplicate packed-buffer option");
    passed &= check_invalid_packed_add(
        graph, &v1_params, unknown_extra,
        "reject unknown packed-buffer option");
    passed &= check_invalid_packed_add(
        graph, &v1_params, missing_size_extra,
        "reject packed pointer without a buffer size");
    passed &= check_invalid_packed_add(
        graph, &v1_params, unterminated_extra,
        "reject packed option list without a terminator");

    CUDA_KERNEL_NODE_PARAMS_v1 both_forms = v1_params;
    uint32_t direct0 = 1;
    uint64_t direct1 = 2;
    void *direct_params[] = { &direct0, &direct1 };
    both_forms.kernelParams = direct_params;
    CUgraphNode failed_add = (CUgraphNode)(uintptr_t)0x5f03;
    passed &= check(cuGraphAddKernelNode(&failed_add, graph, NULL, 0,
                                         &both_forms) == CUDA_ERROR_INVALID_VALUE &&
                        failed_add == NULL,
                    "reject kernelParams and packed extra together");

    size_t node_count = 0;
    passed &= check(cuGraphGetNodes(graph, NULL, &node_count) == CUDA_SUCCESS &&
                        node_count == 0,
                    "invalid packed arguments leave graph unchanged");
    passed &= check(cuGraphAddKernelNode(&node, graph, NULL, 0, &v1_params) ==
                        CUDA_SUCCESS && node != NULL,
                    "Driver v1 adds packed kernel arguments");
    CUDA_KERNEL_NODE_PARAMS_v1 v1_query = {0};
    passed &= check(cuGraphKernelNodeGetParams(node, &v1_query) ==
                        CUDA_SUCCESS && !v1_query.kernelParams &&
                        v1_query.extra &&
                        v1_query.extra[0] == CU_LAUNCH_PARAM_BUFFER_POINTER &&
                        v1_query.extra[2] == CU_LAUNCH_PARAM_BUFFER_SIZE &&
                        v1_query.extra[4] == CU_LAUNCH_PARAM_END,
                    "v1 getter retains packed form with canonical options");
    size_t v1_query_size = 0;
    uint32_t v1_query_value0 = 0;
    uint64_t v1_query_value1 = 0;
    if (v1_query.extra && v1_query.extra[1] && v1_query.extra[3]) {
        memcpy(&v1_query_size, v1_query.extra[3], sizeof(v1_query_size));
        memcpy(&v1_query_value0, v1_query.extra[1], sizeof(v1_query_value0));
        memcpy(&v1_query_value1, (char *)v1_query.extra[1] + 8,
               sizeof(v1_query_value1));
    }
    passed &= check(v1_query_size == 16 && v1_query_value0 == v1_value0 &&
                        v1_query_value1 == v1_value1,
                    "v1 getter owns packed values and bounds the copied extent");
    CUgraph v1_clone = NULL;
    passed &= check(cuGraphClone(&v1_clone, graph) == CUDA_SUCCESS,
                    "clone graph containing packed v1 kernel node");
    size_t v1_clone_count = 1;
    CUgraphNode v1_clone_node = NULL;
    passed &= check(cuGraphGetNodes(v1_clone, &v1_clone_node,
                                    &v1_clone_count) == CUDA_SUCCESS &&
                        v1_clone_count == 1,
                    "query packed node from cloned graph");
    CUDA_KERNEL_NODE_PARAMS_v1 v1_clone_query = {0};
    passed &= check(v1_clone_node &&
                        cuGraphKernelNodeGetParams(v1_clone_node,
                                                   &v1_clone_query) ==
                            CUDA_SUCCESS && v1_clone_query.extra &&
                        v1_clone_query.extra[1] != v1_query.extra[1],
                    "cloned graph returns a separately rebased packed buffer");
    passed &= check(cuGraphDestroy(v1_clone) == CUDA_SUCCESS,
                    "destroy packed v1 cloned graph");
    pack_kernel_arguments(v1_buffer, 0, 0);
    v1_extra[1] = replacement_buffer;
    v1_extra[3] = &replacement_size;

    fixture_kernel_launches = 0;
    fixture_kernel_value0 = 0;
    fixture_kernel_value1 = 0;
    passed &= check(cuGraphInstantiateWithFlags(&executable, graph, 0) ==
                        CUDA_SUCCESS,
                    "instantiate packed v1 kernel node");
    passed &= check(cuGraphLaunch(executable, NULL) == CUDA_SUCCESS &&
                        fixture_kernel_launches == 2 &&
                        fixture_kernel_value0 == v1_value0 &&
                        fixture_kernel_value1 == v1_value1,
                    "v1 graph node owns packed values after caller mutation");
    const uint32_t v1_set_value0 = UINT32_C(0x1234abcd);
    const uint64_t v1_set_value1 = UINT64_C(0x0123456789abcdef);
    uint32_t v1_set_storage0 = v1_set_value0;
    uint64_t v1_set_storage1 = v1_set_value1;
    void *v1_set_kernel_params[] = { &v1_set_storage0, &v1_set_storage1 };
    CUDA_KERNEL_NODE_PARAMS_v1 v1_set_params = {
        .func = fixture_kernel_function,
        .gridDimX = 3, .gridDimY = 2, .gridDimZ = 1,
        .blockDimX = 16, .blockDimY = 2, .blockDimZ = 1,
        .kernelParams = v1_set_kernel_params
    };
    passed &= check(cuGraphKernelNodeSetParams(node, &v1_set_params) ==
                        CUDA_SUCCESS,
                    "v1 source setter changes packed node to kernelParams form");
    v1_set_storage0 = 0;
    v1_set_storage1 = 0;
    memset(&v1_query, 0, sizeof(v1_query));
    passed &= check(cuGraphKernelNodeGetParams(node, &v1_query) == CUDA_SUCCESS &&
                        v1_query.kernelParams && !v1_query.extra &&
                        v1_query.gridDimX == 3,
                    "v1 getter reports current kernelParams representation");
    v1_query_value0 = 0;
    v1_query_value1 = 0;
    if (v1_query.kernelParams) {
        memcpy(&v1_query_value0, v1_query.kernelParams[0],
               sizeof(v1_query_value0));
        memcpy(&v1_query_value1, v1_query.kernelParams[1],
               sizeof(v1_query_value1));
    }
    passed &= check(v1_query_value0 == v1_set_value0 &&
                        v1_query_value1 == v1_set_value1,
                    "v1 source setter stores a deep copy");
    fixture_kernel_launches = 0;
    passed &= check(cuGraphLaunch(executable, NULL) == CUDA_SUCCESS &&
                        fixture_kernel_launches == 2 &&
                        fixture_kernel_value0 == v1_value0 &&
                        fixture_kernel_value1 == v1_value1,
                    "v1 source setter preserves executable's packed snapshot");
    passed &= check(cuGraphExecDestroy(executable) == CUDA_SUCCESS,
                    "destroy packed v1 graph executable");
    passed &= check(cuGraphDestroy(graph) == CUDA_SUCCESS,
                    "destroy packed v1 graph");
    graph = NULL;

    const uint32_t v2_value0 = UINT32_C(0x2468ace0);
    const uint64_t v2_value1 = UINT64_C(0xfedcba9876543210);
    unsigned char v2_buffer[16];
    pack_kernel_arguments(v2_buffer, v2_value0, v2_value1);
    size_t v2_size = sizeof(v2_buffer);
    void *v2_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_SIZE, &v2_size,
        CU_LAUNCH_PARAM_BUFFER_POINTER, v2_buffer,
        CU_LAUNCH_PARAM_END
    };
    const CUDA_KERNEL_NODE_PARAMS_v2 v2_params = {
        .kern = fixture_kernel,
        .ctx = fixture_context,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .kernelParams = NULL,
        .extra = v2_extra
    };
    passed &= check(cuGraphCreate(&graph, 0) == CUDA_SUCCESS,
                    "create graph for packed v2 kernel parameters");
    node = NULL;
    passed &= check(cuGraphAddKernelNode_v2(&node, graph, NULL, 0, &v2_params) ==
                        CUDA_SUCCESS && node != NULL,
                    "Driver v2 adds packed CUkernel arguments");
    pack_kernel_arguments(v2_buffer, 0, 0);
    v2_extra[1] = replacement_buffer;
    v2_extra[3] = &replacement_size;
    passed &= check(cuGraphInstantiateWithFlags(&executable, graph, 0) ==
                        CUDA_SUCCESS,
                    "instantiate packed v2 kernel node");
    fixture_kernel_launches = 0;
    passed &= check(cuGraphLaunch(executable, NULL) == CUDA_SUCCESS &&
                        fixture_kernel_launches == 2 &&
                        fixture_kernel_value0 == v2_value0 &&
                        fixture_kernel_value1 == v2_value1,
                    "v2 graph node owns packed values after caller mutation");

    const uint32_t setter_value0 = UINT32_C(0xa5a55a5a);
    const uint64_t setter_value1 = UINT64_C(0x8877665544332211);
    unsigned char setter_buffer[16];
    pack_kernel_arguments(setter_buffer, setter_value0, setter_value1);
    size_t setter_size = sizeof(setter_buffer);
    void *setter_extra[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, setter_buffer,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &setter_size,
        CU_LAUNCH_PARAM_END
    };
    const CUDA_KERNEL_NODE_PARAMS_v2 setter_params = {
        .func = fixture_kernel_function,
        .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .kernelParams = NULL,
        .extra = setter_extra
    };
    passed &= check(cuGraphKernelNodeSetParams_v2(node, &setter_params) ==
                        CUDA_SUCCESS,
                    "source v2 setter accepts packed arguments");
    CUDA_KERNEL_NODE_PARAMS_v2 source_query = {0};
    passed &= check(cuGraphKernelNodeGetParams_v2(node, &source_query) ==
                        CUDA_SUCCESS && !source_query.kernelParams &&
                        source_query.extra && source_query.extra[1] &&
                        source_query.extra[3],
                    "v2 getter preserves packed representation after source update");
    size_t source_query_size = 0;
    uint32_t source_query_value0 = 0;
    uint64_t source_query_value1 = 0;
    if (source_query.extra && source_query.extra[1] && source_query.extra[3]) {
        memcpy(&source_query_size, source_query.extra[3],
               sizeof(source_query_size));
        memcpy(&source_query_value0, source_query.extra[1],
               sizeof(source_query_value0));
        memcpy(&source_query_value1, (char *)source_query.extra[1] + 8,
               sizeof(source_query_value1));
    }
    passed &= check(source_query_size == 16 &&
                        source_query_value0 == setter_value0 &&
                        source_query_value1 == setter_value1,
                    "source v2 getter owns setter's packed buffer and values");
    fixture_kernel_launches = 0;
    passed &= check(cuGraphLaunch(executable, NULL) == CUDA_SUCCESS &&
                        fixture_kernel_launches == 2 &&
                        fixture_kernel_value0 == v2_value0 &&
                        fixture_kernel_value1 == v2_value1,
                    "source v2 setter leaves existing executable snapshot intact");
    passed &= check(cuGraphExecKernelNodeSetParams_v2(
                        executable, node, &setter_params) == CUDA_SUCCESS,
                    "ExecSetParams accepts packed v2 kernel arguments");
    pack_kernel_arguments(setter_buffer, 0, 0);
    setter_extra[1] = replacement_buffer;
    setter_extra[3] = &replacement_size;
    passed &= check(cuGraphLaunch(executable, NULL) == CUDA_SUCCESS &&
                        fixture_kernel_launches == 4 &&
                        fixture_kernel_value0 == setter_value0 &&
                        fixture_kernel_value1 == setter_value1,
                    "ExecSetParams owns packed values after caller mutation");
    passed &= check(cuGraphExecDestroy(executable) == CUDA_SUCCESS,
                    "destroy packed v2 graph executable");
    passed &= check(cuGraphDestroy(graph) == CUDA_SUCCESS,
                    "destroy packed v2 graph");
    return passed;
}

static int test_graph_kernel_node_capture_extra_params(void)
{
    int passed = 1;
    CUstream stream = (CUstream)(uintptr_t)0x7100;
    passed &= check(cuStreamBeginCapture_v2(
                        stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS,
                    "begin host-only capture for packed kernel getter");
    CudaCaptureStream *capture = NULL;
    passed &= check(nvk_graph_capture_target(fixture_context, stream, &capture) ==
                        CUDA_SUCCESS && capture,
                    "resolve host-only capture stream");
    const size_t sizes[] = { sizeof(uint32_t), sizeof(uint64_t) };
    uint32_t value0 = UINT32_C(0x31415926);
    uint64_t value1 = UINT64_C(0x2718281828459045);
    void *arguments[] = { &value0, &value1 };
    const CudaGraphKernel kernel = {
        .function = fixture_kernel_function,
        .identity = &fixture_kernel_identity,
        .grid = {1, 1, 1}, .block = {32, 1, 1},
        .parameter_count = 2
    };
    if (capture)
        passed &= check(nvk_graph_capture_kernel(capture, &kernel, sizes,
                                                  arguments, true) == CUDA_SUCCESS,
                        "capture packed kernel node with owned metadata");
    CUgraph graph = NULL;
    passed &= check(cuStreamEndCapture(stream, &graph) == CUDA_SUCCESS && graph,
                    "end host-only capture and obtain graph");
    value0 = 0;
    value1 = 0;
    size_t count = 1;
    CUgraphNode node = NULL;
    passed &= check(graph && cuGraphGetNodes(graph, &node, &count) == CUDA_SUCCESS &&
                        count == 1,
                    "query captured packed kernel node");
    CUDA_KERNEL_NODE_PARAMS_v1 params = {0};
    passed &= check(node && cuGraphKernelNodeGetParams(node, &params) ==
                        CUDA_SUCCESS && !params.kernelParams && params.extra &&
                        params.extra[1],
                    "captured getter preserves packed argument form");
    uint32_t got0 = 0;
    uint64_t got1 = 0;
    if (params.extra && params.extra[1]) {
        memcpy(&got0, params.extra[1], sizeof(got0));
        memcpy(&got1, (char *)params.extra[1] + 8, sizeof(got1));
    }
    passed &= check(got0 == UINT32_C(0x31415926) &&
                        got1 == UINT64_C(0x2718281828459045),
                    "captured getter owns values after caller mutation");
    if (graph)
        passed &= check(cuGraphDestroy(graph) == CUDA_SUCCESS,
                        "destroy captured packed kernel graph");
    return passed;
}

/* The fixture links the real graph/user-object implementations against these
 * host-only context and stream stubs. They never initialize a Vulkan device. */
CUresult cuCtxGetCurrent(CUcontext *context)
{
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    *context = fixture_context;
    return CUDA_SUCCESS;
}

cudaError_t cuda_runtime_ensure_context(void)
{
    return cudaSuccess;
}

cudaError_t nvkCudaRuntimeFromDriver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS:
        return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
    default:
        return cudaErrorUnknown;
    }
}

cudaError_t nvkCudaRuntimeSetLastError(cudaError_t error)
{
    if (error != cudaSuccess)
        fixture_runtime_last_error = error;
    return error;
}

CUresult cuStreamGetFlags(CUstream stream, unsigned int *flags)
{
    (void)stream;
    if (!flags)
        return CUDA_ERROR_INVALID_VALUE;
    *flags = 0;
    return CUDA_SUCCESS;
}

void *nvk_cuda_handle_token(void)
{
    return (void *)next_handle++;
}

CUresult nvk_graph_stream_last_submission(CUcontext context, CUstream stream,
                                          uint64_t *serial)
{
    (void)stream;
    if (context != fixture_context || !serial)
        return CUDA_ERROR_INVALID_VALUE;
    *serial = fixture_submission;
    return CUDA_SUCCESS;
}

void nvk_graph_reap_completed_user_objects(CUcontext context)
{
    (void)context;
}

CUresult nvk_graph_validate_event(CUevent event, bool wait)
{
    (void)event;
    (void)wait;
    return CUDA_SUCCESS;
}

bool nvk_graph_kernel_live(CUfunction function, const void *identity)
{
    return function == fixture_kernel_function &&
           identity == &fixture_kernel_identity;
}

const char *nvk_graph_kernel_name(CUfunction function, const void *identity)
{
    return nvk_graph_kernel_live(function, identity) ? "fixture-kernel" : NULL;
}

CUresult nvk_graph_kernel_get_identity(CUcontext context, CUfunction function,
                                       const void **identity)
{
    if (!identity || context != fixture_context)
        return CUDA_ERROR_INVALID_VALUE;
    if (function != fixture_kernel_function)
        return CUDA_ERROR_INVALID_HANDLE;
    *identity = &fixture_kernel_identity;
    return CUDA_SUCCESS;
}

CUresult nvkCuFunctionGetParameterCount(CUfunction function, uint32_t *count)
{
    if (!count || function != fixture_kernel_function)
        return CUDA_ERROR_INVALID_VALUE;
    *count = 2;
    return CUDA_SUCCESS;
}

CUresult nvkCuFunctionGetParameterInfo(CUfunction function, uint32_t ordinal,
                                       uint32_t *offset, uint32_t *size)
{
    if (!offset || !size || function != fixture_kernel_function || ordinal > 1)
        return CUDA_ERROR_INVALID_VALUE;
    *offset = ordinal == 0 ? 0 : 8;
    *size = ordinal == 0 ? sizeof(uint32_t) : sizeof(uint64_t);
    return CUDA_SUCCESS;
}

CUresult cuKernelGetFunction(CUfunction *function, CUkernel kernel)
{
    if (!function)
        return CUDA_ERROR_INVALID_VALUE;
    if (kernel != fixture_kernel)
        return CUDA_ERROR_INVALID_HANDLE;
    *function = fixture_kernel_function;
    return CUDA_SUCCESS;
}

CudaGraphAllocation *nvk_graph_find_allocation(CUcontext context,
                                                CUdeviceptr address)
{
    (void)context;
    (void)address;
    return NULL;
}

CUresult nvk_graph_reserve_allocation(CUcontext context, CUgraph owner,
                                      bool capturing, size_t bytes,
                                      CudaGraphAllocation **out,
                                      CUdeviceptr *address)
{
    (void)context;
    (void)owner;
    (void)capturing;
    (void)bytes;
    if (out)
        *out = NULL;
    if (address)
        *address = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
}

bool nvk_graph_hold_free(CudaGraphAllocation *block, CUgraph graph, bool capturing)
{
    (void)block;
    (void)graph;
    (void)capturing;
    return false;
}

void nvk_graph_release_allocation(CudaGraphAllocation *block, bool free_node)
{
    (void)block;
    (void)free_node;
}

void nvk_graph_end_allocation_capture(CudaGraphAllocation *block)
{
    (void)block;
}

void nvk_graph_clear_allocation_validation(CudaGraphAllocation *block)
{
    (void)block;
}

CUresult nvk_graph_allocate_on_launch(CudaGraphAllocation *block,
                                      CUstream stream, bool auto_free)
{
    (void)block;
    (void)stream;
    (void)auto_free;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult nvk_graph_free_on_launch(CudaGraphAllocation *block, CUstream stream)
{
    (void)block;
    (void)stream;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuEventRecord(CUevent event, CUstream stream)
{
    (void)event;
    (void)stream;
    return CUDA_SUCCESS;
}

CUresult cuStreamWaitEvent(CUstream stream, CUevent event, unsigned int flags)
{
    (void)stream;
    (void)event;
    (void)flags;
    return CUDA_SUCCESS;
}

CUresult cuFuncGetAttribute(int *value, CUfunction_attribute attribute,
                            CUfunction function)
{
    if (!value || function != fixture_kernel_function)
        return CUDA_ERROR_INVALID_VALUE;
    if (attribute != CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
        return CUDA_ERROR_NOT_SUPPORTED;
    *value = 1024;
    return CUDA_SUCCESS;
}

CUresult cuLaunchHostFunc(CUstream stream, CUhostFn function, void *data)
{
    (void)stream;
    if (!function)
        return CUDA_ERROR_INVALID_VALUE;
    if (nvk_graph_replay_phase() == GRAPH_REPLAY_ENQUEUE)
        function(data);
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(CUfunction function, unsigned int gx, unsigned int gy,
                        unsigned int gz, unsigned int bx, unsigned int by,
                        unsigned int bz, unsigned int shared, CUstream stream,
                        void **parameters, void **extra)
{
    (void)gx; (void)gy; (void)gz;
    (void)bx; (void)by; (void)bz;
    (void)shared;
    (void)stream;
    if (function != fixture_kernel_function || extra || !parameters)
        return CUDA_ERROR_INVALID_VALUE;
    memcpy(&fixture_kernel_value0, parameters[0], sizeof(fixture_kernel_value0));
    memcpy(&fixture_kernel_value1, parameters[1], sizeof(fixture_kernel_value1));
    ++fixture_kernel_launches;
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr destination, const void *source,
                              size_t bytes, CUstream stream)
{
    (void)destination; (void)source; (void)bytes; (void)stream;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuMemcpyDtoHAsync_v2(void *destination, CUdeviceptr source,
                              size_t bytes, CUstream stream)
{
    (void)destination; (void)source; (void)bytes; (void)stream;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr destination, CUdeviceptr source,
                              size_t bytes, CUstream stream)
{
    (void)destination; (void)source; (void)bytes; (void)stream;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuMemsetD8Async(CUdeviceptr destination, unsigned char value,
                         size_t bytes, CUstream stream)
{
    (void)destination; (void)value; (void)bytes; (void)stream;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult nvkCuMemsetPitchedPattern(CUdeviceptr destination, uint32_t pattern,
                                   size_t element_size, size_t width, size_t height,
                                   size_t depth, size_t pitch, size_t slice_pitch,
                                   CUstream stream, int synchronous)
{
    (void)destination; (void)pattern; (void)element_size;
    (void)width; (void)height; (void)depth;
    (void)pitch; (void)slice_pitch; (void)stream; (void)synchronous;
    return CUDA_ERROR_NOT_SUPPORTED;
}

int main(void)
{
    int passed = 1;
    passed &= test_graph_retain_release();
    passed &= test_clone_exec_child_update();
    passed &= test_exec_update_and_failed_update();
    passed &= test_runtime_user_object_wrappers();
    passed &= test_graph_add_kernel_node();
    passed &= test_graph_packed_kernel_arguments();
    passed &= test_graph_kernel_node_capture_extra_params();
    if (!passed)
        return 1;
    puts("PASS CUDA graph and user-object APIs, explicit kernel-node creation/replay, and completion leases (host-only)");
    return 0;
}
