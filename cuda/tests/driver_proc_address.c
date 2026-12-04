#define _POSIX_C_SOURCE 200809L

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef cuGraphAddKernelNode
#undef cuGraphAddKernelNode
#endif

static void check(int condition, const char *operation)
{
    if (!condition) {
        fprintf(stderr, "driver_proc_address failed: %s\n", operation);
        exit(EXIT_FAILURE);
    }
}

static void *resolve(const char *name, int version, unsigned flags)
{
    void *driver = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    check(cuGetProcAddress_v2(name, &driver, version, flags, &status) == CUDA_SUCCESS &&
          status == CU_GET_PROC_ADDRESS_SUCCESS && driver, name);

    void *runtime = NULL;
    enum cudaDriverEntryPointQueryResult runtime_status = cudaDriverEntryPointSymbolNotFound;
    check(cudaGetDriverEntryPointByVersion(name, &runtime, (unsigned)version, flags,
                                            &runtime_status) == cudaSuccess &&
          runtime_status == cudaDriverEntryPointSuccess && runtime == driver, name);
    return driver;
}

static void check_missing(const char *name, int version, CUdriverProcAddressQueryResult expected)
{
    void *address = (void *)(uintptr_t)1;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SUCCESS;
    check(cuGetProcAddress_v2(name, &address, version, 0, &status) == CUDA_SUCCESS &&
          !address && status == expected, name);
}

/* The official CUDA header defines source aliases for some versioned ABIs.
 * Take the type from the explicit declaration and request its public base name. */
#define BIND(local, declaration, base, version, flags) \
    __typeof__(&declaration) local = (__typeof__(&declaration))resolve(base, version, flags)
#define OK(expr) check((expr) == CUDA_SUCCESS, #expr)

static void check_library_resolver_entries(void)
{
    static const struct {
        const char *name;
        int since;
    } entries[] = {
        { "cuKernelGetAttribute", 12000 },
        { "cuKernelSetAttribute", 12000 },
        { "cuKernelGetFunction", 12000 },
        { "cuKernelGetLibrary", 12050 },
        { "cuKernelGetName", 12030 },
        { "cuKernelGetParamInfo", 12040 },
        { "cuLibraryEnumerateKernels", 12040 },
        { "cuLibraryGetGlobal", 12000 },
        { "cuLibraryGetKernel", 12000 },
        { "cuLibraryGetKernelCount", 12040 },
        { "cuLibraryGetModule", 12000 },
        { "cuLibraryLoadData", 12000 },
        { "cuLibraryLoadFromFile", 12000 },
        { "cuLibraryUnload", 12000 },
        { "cuModuleGetLoadingMode", 11070 },
    };
    for (size_t i = 0; i < sizeof(entries) / sizeof(entries[0]); ++i) {
        resolve(entries[i].name, entries[i].since, 0);
        check_missing(entries[i].name, entries[i].since - 1,
                      CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    }
    puts("PASS CUDA 12.9 library and module-loading resolver ABI versions");
}

static void check_ptds_memory_entrypoints(void)
{
    const unsigned ptsz = CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM;
    BIND(upload, cuMemcpyHtoD, "cuMemcpyHtoD", 12090, ptsz);
    BIND(download, cuMemcpyDtoH, "cuMemcpyDtoH", 12090, ptsz);
    BIND(copy, cuMemcpyDtoD, "cuMemcpyDtoD", 12090, ptsz);
    BIND(fill, cuMemsetD8, "cuMemsetD8", 12090, ptsz);
    enum { N = 1024 };
    CUdeviceptr src, dst, mapped;
    void *host = NULL;
    unsigned char input[N - 2], actual[N];
    memset(input, 0x37, sizeof(input));
    OK(cuMemAlloc(&src, N));
    OK(cuMemAlloc(&dst, N));
    OK(fill(dst, 0x46, N));
    OK(upload(src + 1, input, sizeof(input)));
    memset(input, 0, sizeof(input));

    CUgraph graph;
    CUgraphExec exec;
    OK(cuStreamBeginCapture(CU_STREAM_PER_THREAD, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    OK(fill(dst + 1, 0x55, N - 2));
    OK(copy(dst + 1, src + 1, N - 2));
    OK(cuStreamEndCapture(CU_STREAM_PER_THREAD, &graph));
    size_t count = 0;
    OK(cuGraphGetNodes(graph, NULL, &count));
    check(count == 2, "resolved PTDS fill and copy became graph nodes");
    OK(cuGraphInstantiateWithFlags(&exec, graph, 0));
    OK(cuGraphLaunch(exec, CU_STREAM_PER_THREAD));
    OK(download(actual, dst, N));
    check(actual[0] == 0x46 && actual[N - 1] == 0x46, "PTDS device copy guards");
    for (size_t i = 1; i < N - 1; ++i)
        check(actual[i] == 0x37, "PTDS staged host copy and graph replay");
    OK(cuGraphExecDestroy(exec));
    OK(cuGraphDestroy(graph));

    OK(cuMemAllocHost(&host, N));
    memset(host, 0x47, N);
    OK(cuMemHostGetDevicePointer(&mapped, host, 0));
    OK(fill(mapped + 1, 0x68, N - 2));
    const unsigned char *pinned = host;
    check(pinned[0] == 0x47 && pinned[N - 1] == 0x47, "mapped-host fill guards");
    for (size_t i = 1; i < N - 1; ++i)
        check(pinned[i] == 0x68, "PTDS pinned-host fill complete on return");
    OK(cuMemFreeHost(host));
    OK(cuMemFree(dst));
    OK(cuMemFree(src));
    puts("PASS CUDA Driver PTDS memory lookup, captured copy/fill, staged download and mapped-host completion");
}

static void check_graph_event_entrypoints(CUdevice device)
{
    const struct {
        const char *name;
        void *symbol;
    } entries[] = {
        { "cuGraphAddEventRecordNode", (void *)cuGraphAddEventRecordNode },
        { "cuGraphAddEventWaitNode", (void *)cuGraphAddEventWaitNode },
        { "cuGraphEventRecordNodeGetEvent", (void *)cuGraphEventRecordNodeGetEvent },
        { "cuGraphEventRecordNodeSetEvent", (void *)cuGraphEventRecordNodeSetEvent },
        { "cuGraphEventWaitNodeGetEvent", (void *)cuGraphEventWaitNodeGetEvent },
        { "cuGraphEventWaitNodeSetEvent", (void *)cuGraphEventWaitNodeSetEvent },
        { "cuGraphExecEventRecordNodeSetEvent", (void *)cuGraphExecEventRecordNodeSetEvent },
        { "cuGraphExecEventWaitNodeSetEvent", (void *)cuGraphExecEventWaitNodeSetEvent },
    };
    for (size_t i = 0; i < sizeof(entries) / sizeof(entries[0]); ++i) {
        check_missing(entries[i].name, 11000, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
        check(resolve(entries[i].name, 11010, 0) == entries[i].symbol, entries[i].name);
    }
    check_missing("cuEventRecordWithFlags", 11000, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    check(resolve("cuEventRecordWithFlags", 11010, CU_GET_PROC_ADDRESS_LEGACY_STREAM) !=
          resolve("cuEventRecordWithFlags", 11010, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM),
          "flagged event record legacy and per-thread entry points");

    BIND(add_wait, cuGraphAddEventWaitNode, "cuGraphAddEventWaitNode", 11010, 0);
    CUcontext primary, popped;
    CUstream producer, consumer;
    CUgraph graph;
    CUgraphNode node;
    CUgraphExec exec;
    CUevent ready;
    CUdeviceptr buffer;
    const size_t bytes = 32u * 1024 * 1024;
    OK(cuDevicePrimaryCtxRetain(&primary, device));
    OK(cuCtxPushCurrent(primary));
    OK(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING));
    OK(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING));
    OK(cuMemAlloc(&buffer, bytes));
    for (unsigned i = 0; i < 4; ++i)
        OK(cuMemsetD8Async(buffer, (unsigned char)i, bytes, producer));
    OK(cuEventRecord(ready, producer));
    CUresult pending = cuEventQuery(ready);
    check(pending == CUDA_ERROR_NOT_READY || pending == CUDA_SUCCESS, "producer event status");
    OK(cuCtxPopCurrent(&popped));
    check(popped == primary, "restore explicit graph context");
    OK(cuGraphCreate(&graph, 0));
    check(cuGraphAddEventRecordNode(&node, graph, NULL, 0, ready) == CUDA_ERROR_INVALID_VALUE,
          "foreign events are usable for waits");
    OK(add_wait(&node, graph, NULL, 0, ready));
    OK(cuGraphInstantiateWithFlags(&exec, graph, 0));
    OK(cuStreamCreate(&consumer, CU_STREAM_NON_BLOCKING));
    OK(cuGraphLaunch(exec, consumer));
    OK(cuStreamSynchronize(consumer));
    OK(cuGraphExecDestroy(exec));
    OK(cuGraphDestroy(graph));
    OK(cuStreamDestroy(consumer));
    OK(cuCtxPushCurrent(primary));
    OK(cuEventQuery(ready));
    OK(cuEventDestroy(ready));
    OK(cuMemFree(buffer));
    OK(cuStreamDestroy(producer));
    OK(cuCtxPopCurrent(&popped));
    OK(cuDevicePrimaryCtxRelease(device));
    printf("PASS CUDA Driver graph event ABI, primary-to-explicit context wait, producer %s\n",
           pending == CUDA_ERROR_NOT_READY ? "pending before launch" : "already complete");
}

static void check_graph_dependency_entrypoints(void)
{
    BIND(add_legacy, cuGraphAddDependencies, "cuGraphAddDependencies", 10000, 0);
    BIND(add_before_v2, cuGraphAddDependencies, "cuGraphAddDependencies", 12020, 0);
    BIND(add_v2, cuGraphAddDependencies_v2, "cuGraphAddDependencies", 12030, 0);
    BIND(remove_legacy, cuGraphRemoveDependencies, "cuGraphRemoveDependencies", 10000, 0);
    BIND(remove_v2, cuGraphRemoveDependencies_v2, "cuGraphRemoveDependencies", 12030, 0);
    BIND(dependencies_legacy, cuGraphNodeGetDependencies,
         "cuGraphNodeGetDependencies", 10000, 0);
    BIND(dependencies_v2, cuGraphNodeGetDependencies_v2,
         "cuGraphNodeGetDependencies", 12030, 0);
    BIND(dependents_legacy, cuGraphNodeGetDependentNodes,
         "cuGraphNodeGetDependentNodes", 10000, 0);
    BIND(dependents_v2, cuGraphNodeGetDependentNodes_v2,
         "cuGraphNodeGetDependentNodes", 12030, 0);

    check((void *)add_legacy == (void *)cuGraphAddDependencies &&
          (void *)add_before_v2 == (void *)cuGraphAddDependencies,
          "legacy graph dependency lookup versions");
    check((void *)add_v2 == (void *)cuGraphAddDependencies_v2,
          "CUDA 12.3 graph add dependency ABI");
    check((void *)remove_legacy == (void *)cuGraphRemoveDependencies &&
          (void *)remove_v2 == (void *)cuGraphRemoveDependencies_v2,
          "versioned graph remove dependency ABI");
    check((void *)dependencies_legacy == (void *)cuGraphNodeGetDependencies &&
          (void *)dependencies_v2 == (void *)cuGraphNodeGetDependencies_v2,
          "versioned graph dependency query ABI");
    check((void *)dependents_legacy == (void *)cuGraphNodeGetDependentNodes &&
          (void *)dependents_v2 == (void *)cuGraphNodeGetDependentNodes_v2,
          "versioned graph dependent-node query ABI");
}

static void check_graph_kernel_node_entrypoints(void)
{
    BIND(add_legacy, cuGraphAddKernelNode, "cuGraphAddKernelNode", 10000, 0);
    BIND(add_before_v2, cuGraphAddKernelNode, "cuGraphAddKernelNode", 11040, 0);
    BIND(add_v2, cuGraphAddKernelNode_v2, "cuGraphAddKernelNode", 12000, 0);
    check((void *)add_legacy == (void *)cuGraphAddKernelNode &&
          (void *)add_before_v2 == (void *)cuGraphAddKernelNode,
          "legacy CUDA 10 graph kernel-node ABI selection");
    check((void *)add_v2 == (void *)cuGraphAddKernelNode_v2,
          "CUDA 12 CUkernel graph kernel-node ABI selection");
    check(resolve("cuGraphAddKernelNode_v2", 12000, 0) ==
              (void *)cuGraphAddKernelNode_v2,
          "explicit CUDA 12 graph kernel-node symbol");
    check_missing("cuGraphAddKernelNode", 9999,
                  CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    check_missing("cuGraphAddKernelNode_v2", 11999,
                  CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
}

static void check_graph_host_node_entrypoints(void)
{
    static const struct {
        const char *name;
        int since;
        void *symbol;
    } entries[] = {
        { "cuGraphAddHostNode", 10000, (void *)cuGraphAddHostNode },
        { "cuGraphHostNodeGetParams", 10000, (void *)cuGraphHostNodeGetParams },
        { "cuGraphHostNodeSetParams", 10000, (void *)cuGraphHostNodeSetParams },
        { "cuGraphExecHostNodeSetParams", 10020,
          (void *)cuGraphExecHostNodeSetParams },
    };
    for (size_t i = 0; i < sizeof(entries) / sizeof(entries[0]); ++i) {
        check_missing(entries[i].name, entries[i].since - 1,
                      CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
        check(resolve(entries[i].name, entries[i].since, 0) == entries[i].symbol,
              entries[i].name);
        check(resolve(entries[i].name, 12090, 0) == entries[i].symbol,
              "latest Driver and Runtime resolver address");
    }

    BIND(add, cuGraphAddHostNode, "cuGraphAddHostNode", 10000, 0);
    BIND(get, cuGraphHostNodeGetParams, "cuGraphHostNodeGetParams", 10000, 0);
    BIND(set, cuGraphHostNodeSetParams, "cuGraphHostNodeSetParams", 10000, 0);
    BIND(exec_set, cuGraphExecHostNodeSetParams,
         "cuGraphExecHostNodeSetParams", 10020, 0);
    check(add == cuGraphAddHostNode && get == cuGraphHostNodeGetParams &&
          set == cuGraphHostNodeSetParams &&
          exec_set == cuGraphExecHostNodeSetParams,
          "typed CUDA host-node entrypoint ABI");
    puts("PASS CUDA Driver and Runtime host-node resolver versions and ABI");
}

static void check_event_timing(CUevent disabled)
{
    BIND(elapsed, cuEventElapsedTime, "cuEventElapsedTime", 12070, 0);
    BIND(elapsed_v2, cuEventElapsedTime_v2, "cuEventElapsedTime", 12080, 0);
    check(elapsed == cuEventElapsedTime && elapsed_v2 == cuEventElapsedTime_v2,
          "legacy and CUDA 12.8 elapsed-time ABI selection");
    check(resolve("cuEventElapsedTime_v2", 12090, 0) == (void *)elapsed_v2,
          "explicit elapsed-time v2 ABI selection");
    check_missing("cuEventElapsedTime_v2", 12070, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);

    CUevent start, end, discarded;
    CUstream first, second;
    OK(cuStreamCreate(&first, CU_STREAM_NON_BLOCKING));
    OK(cuStreamCreate(&second, CU_STREAM_NON_BLOCKING));
    OK(cuEventCreate(&start, CU_EVENT_DEFAULT));
    OK(cuEventCreate(&end, CU_EVENT_BLOCKING_SYNC));
    OK(cuEventCreate(&discarded, CU_EVENT_DEFAULT));
    float milliseconds = -1.0f;
    check(elapsed(&milliseconds, start, end) == CUDA_ERROR_INVALID_HANDLE &&
          milliseconds == -1.0f, "unrecorded Driver events preserve output");
    check(elapsed(&milliseconds, NULL, end) == CUDA_ERROR_INVALID_HANDLE &&
          milliseconds == -1.0f, "null Driver event preserves output");

    OK(cuEventRecord(start, first));
    OK(cuEventSynchronize(start));
    check(elapsed(&milliseconds, disabled, start) == CUDA_ERROR_INVALID_HANDLE &&
          milliseconds == -1.0f, "timing-disabled Driver event preserves output");
    struct timespec delay = { .tv_nsec = 20000000 };
    int sleep_result;
    do {
        sleep_result = nanosleep(&delay, &delay);
    } while (sleep_result != 0 && errno == EINTR);
    check(sleep_result == 0, "separate device timestamps across submissions");

    const size_t bytes = 32u * 1024 * 1024;
    CUdeviceptr buffer;
    OK(cuMemAlloc(&buffer, bytes));
    for (unsigned i = 0; i < 4; ++i)
        OK(cuMemsetD8Async(buffer, (unsigned char)i, bytes, first));
    OK(cuEventRecord(discarded, first));
    OK(cuEventRecord(discarded, second));
    OK(cuEventDestroy(discarded));
    OK(cuEventRecord(end, second));
    CUresult pending = elapsed_v2(&milliseconds, start, end);
    check(pending == CUDA_SUCCESS || (pending == CUDA_ERROR_NOT_READY && milliseconds == -1.0f),
          "pending Driver event query is nonblocking and preserves unfinished output");
    OK(cuEventSynchronize(end));

    float reversed, identical, modern;
    OK(elapsed(&milliseconds, start, end));
    OK(elapsed_v2(&modern, start, end));
    OK(elapsed_v2(&reversed, end, start));
    OK(elapsed(&identical, end, end));
    check(isfinite(milliseconds) && milliseconds >= 10.0f &&
          reversed == -milliseconds && identical == 0.0f && modern == milliseconds,
          "elapsed time uses a consistent device clock across submissions and streams");
    printf("PASS CUDA Driver GPU event timing: %.6f / %.6f ms, same event zero, %s, "
           "re-record and destroy\n", milliseconds, reversed,
           pending == CUDA_ERROR_NOT_READY ? "NOT_READY observed" : "already complete");

    OK(cuEventRecord(end, first));
    OK(cuEventSynchronize(end));
    OK(elapsed(&modern, start, end));
    check(modern >= milliseconds, "re-record publishes the latest device timestamp");
    OK(cuEventDestroy(end));
    OK(cuEventDestroy(start));
    OK(cuMemFree(buffer));
    OK(cuStreamDestroy(second));
    OK(cuStreamDestroy(first));
}

static void check_legacy_primary_context(CUdevice device)
{
    BIND(set_flags, cuDevicePrimaryCtxSetFlags_v2, "cuDevicePrimaryCtxSetFlags", 7000, 0);
    BIND(release_legacy, cuDevicePrimaryCtxRelease_v2, "cuDevicePrimaryCtxRelease", 7000, 0);
    check((void *)set_flags != resolve("cuDevicePrimaryCtxSetFlags", 11000, 0),
          "legacy and current primary context flag entrypoints differ");
    check((void *)release_legacy != resolve("cuDevicePrimaryCtxRelease", 11000, 0),
          "legacy and current primary context release entrypoints differ");

    unsigned int flags;
    int active;
    CUcontext primary, current;
    OK(cuDevicePrimaryCtxGetState(device, &flags, &active));
    check(!active, "primary context starts inactive");
    OK(set_flags(device, CU_CTX_SCHED_YIELD));
    OK(cuDevicePrimaryCtxRetain(&primary, device));
    check(set_flags(device, CU_CTX_SCHED_BLOCKING_SYNC) == CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE,
          "legacy flags reject active primary context");
    OK(cuDevicePrimaryCtxSetFlags_v2(device, CU_CTX_SCHED_BLOCKING_SYNC));
    OK(cuDevicePrimaryCtxGetState(device, &flags, &active));
    check(active && (flags & CU_CTX_SCHED_MASK) == CU_CTX_SCHED_BLOCKING_SYNC,
          "current flags update active primary context");

    OK(cuCtxPushCurrent(primary));
    OK(release_legacy(device));
    OK(cuCtxGetCurrent(&current));
    check(!current, "legacy release destroys last retained context even when current");
    OK(cuDevicePrimaryCtxGetState(device, &flags, &active));
    check(!active, "primary context is inactive after legacy release");
    puts("PASS CUDA 7 primary context release and flags ABI and lifecycle");
}

int main(int argc, char **argv)
{
    check(argc == 2, "supply the sm_86 vector_add cubin");
    const unsigned ptsz = CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM;
    check_missing("cuNoSuchEntry", 12090, CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);
    check_missing("cuMemAlloc", 3010, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    check_missing("cuStreamGetCtx_v2", 12040, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    check_missing("cuFuncGetParamInfo", 12030, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    check_missing("cuInit", 13000, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    void *address = (void *)(uintptr_t)1;
    check(cuGetProcAddress_v2("cuInit", &address, 12090, 3, NULL) == CUDA_ERROR_INVALID_VALUE &&
          !address, "invalid flags");
    typedef CUresult (*LegacyLookup)(const char *, void **, int, uint64_t);
    LegacyLookup legacy = (LegacyLookup)resolve("cuGetProcAddress", 11030, 0);
    check(legacy("cuNoSuchEntry", &address, 11030, 0) == CUDA_ERROR_NOT_FOUND &&
          !address, "four-argument resolver missing symbol");
    OK(legacy("cuInit", &address, 11030, 0));
    check(address == (void *)cuInit, "four-argument resolver success");
    check_graph_dependency_entrypoints();
    check_graph_kernel_node_entrypoints();
    check_graph_host_node_entrypoints();
    check_library_resolver_entries();
    typedef CUresult (*ModernLookup)(const char *, void **, int, uint64_t,
                                     CUdriverProcAddressQueryResult *);
    ModernLookup modern = (ModernLookup)resolve("cuGetProcAddress", 12000, 0);
    CUdriverProcAddressQueryResult status;
    OK(modern("cuInit", &address, 12000, 0, &status));
    check(status == CU_GET_PROC_ADDRESS_SUCCESS && address == (void *)cuInit,
          "five-argument resolver selection");

    BIND(init, cuInit, "cuInit", 12090, 0);
    BIND(get_device, cuDeviceGet, "cuDeviceGet", 12090, 0);
    BIND(create2, cuCtxCreate_v2, "cuCtxCreate", 11030, 0);
    BIND(create3, cuCtxCreate_v3, "cuCtxCreate", 11040, 0);
    BIND(create4, cuCtxCreate_v4, "cuCtxCreate", 12090, 0);
    BIND(destroy, cuCtxDestroy_v2, "cuCtxDestroy", 12090, 0);
    CUdevice device;
    CUcontext context = NULL;
    OK(init(0));
    OK(get_device(&device, 0));
    OK(create2(&context, 0, device));
    OK(destroy(context));
    check(create3(&context, NULL, 1, 0, device) == CUDA_ERROR_INVALID_VALUE, "missing affinity");
    CUexecAffinityParam affinity = { .type = CU_EXEC_AFFINITY_TYPE_SM_COUNT,
                                     .param.smCount.val = 4 };
    CUctxCigParam cig = { .sharedDataType = CIG_DATA_TYPE_NV_BLOB };
    CUctxCreateParams params = { .execAffinityParams = &affinity, .numExecAffinityParams = 1 };
    check(create3(&context, &affinity, 1, 0, device) == CUDA_ERROR_NOT_SUPPORTED,
          "unavailable SM affinity");
    check(create4(&context, &params, 0, device) == CUDA_ERROR_NOT_SUPPORTED,
          "unavailable SM affinity via modern context ABI");
    params = (CUctxCreateParams){ .cigParams = &cig };
    check(create4(&context, &params, 0, device) == CUDA_ERROR_NOT_SUPPORTED,
          "unavailable graphics context mode");
    OK(create3(&context, NULL, 0, 0, device));
    OK(destroy(context));
    OK(create4(&context, NULL, 0, device));

    BIND(get_stream_context, cuStreamGetCtx, "cuStreamGetCtx", 12040, 0);
    BIND(get_contexts, cuStreamGetCtx_v2, "cuStreamGetCtx", 12050, ptsz);
    CUcontext current = NULL;
    CUgreenCtx green = (CUgreenCtx)(uintptr_t)1;
    OK(get_stream_context(NULL, &current));
    check(current == context, "CUDA 12.4 stream context");
    OK(get_contexts(NULL, &current, &green));
    check(current == context && !green, "CUDA 12.5 stream and green context");

    BIND(allocate, cuMemAlloc_v2, "cuMemAlloc", 12090, 0);
    BIND(release, cuMemFree_v2, "cuMemFree", 12090, 0);
    BIND(upload, cuMemcpyHtoD, "cuMemcpyHtoD", 12090, 0);
    BIND(download, cuMemcpyDtoH, "cuMemcpyDtoH", 12090, 0);
    BIND(load, cuModuleLoad, "cuModuleLoad", 12090, 0);
    BIND(get_kernel, cuModuleGetFunction, "cuModuleGetFunction", 12090, 0);
    BIND(launch, cuLaunchKernel, "cuLaunchKernel", 12090, ptsz);
    BIND(record, cuEventRecord, "cuEventRecord", 12090, ptsz);
    BIND(sync, cuEventSynchronize, "cuEventSynchronize", 12090, 0);
    BIND(create_event, cuEventCreate, "cuEventCreate", 12090, 0);
    BIND(destroy_event, cuEventDestroy_v2, "cuEventDestroy", 12090, 0);
    BIND(unload, cuModuleUnload, "cuModuleUnload", 12090, 0);
    check((void *)launch != resolve("cuLaunchKernel", 12090, CU_GET_PROC_ADDRESS_LEGACY_STREAM),
          "per-thread and legacy kernel launch entry points");
    check(resolve("cuLaunchKernel", 4000, ptsz) == resolve("cuLaunchKernel", 4000, CU_GET_PROC_ADDRESS_LEGACY_STREAM),
          "pre-PTDS launch fallback");

#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    check(resolve("cuLaunchKernel", 12090, 0) == (void *)cuLaunchKernel,
          "per-thread header redirects default dynamic and direct launch");
    check(resolve("cuMemcpyHtoD", 12090, 0) == (void *)cuMemcpyHtoD,
          "per-thread header redirects synchronous transfer");
#else
    check(resolve("cuLaunchKernel", 12090, 0) == (void *)cuLaunchKernel,
          "legacy header selects direct launch");
#endif
    enum { N = 65 };
    unsigned left[N], right[N], actual[N + 2];
    unsigned count = N;
    for (unsigned i = 0; i < count; ++i) {
        left[i] = 17 * i;
        right[i] = 4 + i * i;
    }
    memset(actual, 0xa5, sizeof(actual));
    CUdeviceptr a, b, output;
    CUmodule module;
    CUfunction kernel;
    CUevent event;
    OK(allocate(&a, sizeof(left)));
    OK(allocate(&b, sizeof(right)));
    OK(allocate(&output, sizeof(actual)));
    OK(upload(a, left, sizeof(left)));
    OK(upload(b, right, sizeof(right)));
    OK(upload(output, actual, sizeof(actual)));
    OK(load(&module, argv[1]));
    OK(get_kernel(&kernel, module, "vector_add"));
    BIND(param_info, cuFuncGetParamInfo, "cuFuncGetParamInfo", 12040, 0);
    size_t param_offset = 0, param_size = 0;
    OK(param_info(kernel, 3, &param_offset, &param_size));
    check(param_offset == 24 && param_size == sizeof(unsigned), "resolved kernel parameter ABI");
    OK(create_event(&event, CU_EVENT_DISABLE_TIMING));
    CUdeviceptr payload = output + sizeof(actual[0]);
    void *arguments[] = { &a, &b, &payload, &count };
    OK(launch(kernel, 2, 1, 1, 64, 1, 1, 0, NULL, arguments, NULL));
    OK(record(event, NULL));
    OK(sync(event));
    OK(download(actual, output, sizeof(actual)));
    for (unsigned i = 0; i < count; ++i)
        check(actual[i + 1] == left[i] + right[i], "resolved launch result");
    check(actual[0] == 0xa5a5a5a5u && actual[N + 1] == 0xa5a5a5a5u, "output guards");
    check_event_timing(event);
    check_ptds_memory_entrypoints();
    check_graph_event_entrypoints(device);
    OK(destroy_event(event));
    OK(unload(module));
    OK(release(output));
    OK(release(b));
    OK(release(a));
    OK(destroy(context));
    check_legacy_primary_context(device);
    puts("PASS versioned CUDA Driver/Runtime lookup, 3 context ABIs, 2 stream context ABIs, "
         "PTDS kernel and event, 65 values and 2 guards");
    return EXIT_SUCCESS;
}
