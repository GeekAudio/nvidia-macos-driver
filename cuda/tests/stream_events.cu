#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cmath>

extern "C" __global__ void vector_add(const unsigned int *left,
                                      const unsigned int *right,
                                      unsigned int *output,
                                      unsigned int count)
{
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = left[index] + right[index];
}

static bool check(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess)
        return true;
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(error), static_cast<int>(error));
    return false;
}

static bool check_query(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess || error == cudaErrorNotReady)
        return true;
    return check(error, operation);
}

using StreamGetCtxV1 = CUresult (*)(CUstream, CUcontext *);
using StreamGetCtxV2 = CUresult (*)(CUstream, CUcontext *, CUgreenCtx *);

static bool check_driver(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return true;
    std::fprintf(stderr, "%s failed with Driver result %d\n",
                 operation, result);
    return false;
}

static bool expect_driver_status(CUresult actual,
                                 CUresult expected,
                                 const char *operation)
{
    if (actual == expected)
        return true;
    std::fprintf(stderr, "%s returned Driver result %d, expected %d\n",
                 operation, actual, expected);
    return false;
}

static bool expect_current_context(CUcontext expected, const char *operation)
{
    CUcontext current = nullptr;
    if (!check_driver(cuCtxGetCurrent(&current), operation))
        return false;
    if (current == expected)
        return true;
    std::fprintf(stderr, "%s returned context %p, expected %p\n",
                 operation, static_cast<void *>(current),
                 static_cast<void *>(expected));
    return false;
}

static bool test_context_stack(CUcontext primary, CUdevice device)
{
    CUcontext explicit_context = nullptr;
    CUcontext stale_explicit = nullptr;
    CUcontext popped = nullptr;
    CUdevice current_device = -1;
    bool passed = false;

    if (!expect_current_context(primary, "initial context stack") ||
        !check_driver(cuCtxGetDevice(&current_device), "cuCtxGetDevice(primary)") ||
        current_device != device)
        goto cleanup;

    /* Push the same live primary context twice, then verify pop returns the
     * popped handle and restores the previous top instead of clearing it. */
    if (!check_driver(cuCtxPushCurrent_v2(primary), "push duplicate primary") ||
        !expect_current_context(primary, "current after duplicate primary push"))
        goto cleanup;
    popped = nullptr;
    if (!check_driver(cuCtxPopCurrent_v2(&popped), "pop duplicate primary") ||
        popped != primary ||
        !expect_current_context(primary, "current after duplicate primary pop"))
        goto cleanup;

    /* Create pushes a new context. SetCurrent replaces only the top entry;
     * destroying a noncurrent context removes its buried stack reference. */
    if (!check_driver(cuCtxCreate_v2(&explicit_context, 0, device),
                      "create explicit context on stack") ||
        !explicit_context || explicit_context == primary ||
        !expect_current_context(explicit_context, "current after context create") ||
        !check_driver(cuCtxGetDevice(&current_device), "cuCtxGetDevice(explicit)") ||
        current_device != device ||
        !check_driver(cuCtxPushCurrent_v2(explicit_context),
                      "push duplicate explicit context"))
        goto cleanup;

    popped = nullptr;
    if (!check_driver(cuCtxPopCurrent_v2(&popped), "pop duplicate explicit context") ||
        popped != explicit_context ||
        !expect_current_context(explicit_context, "current after explicit pop") ||
        !check_driver(cuCtxSetCurrent(primary), "replace explicit top with primary") ||
        !expect_current_context(primary, "current after SetCurrent(primary)") ||
        !check_driver(cuCtxSetCurrent(explicit_context),
                      "replace primary top with explicit") ||
        !expect_current_context(explicit_context, "current after SetCurrent(explicit)"))
        goto cleanup;

    if (!check_driver(cuCtxPushCurrent_v2(explicit_context),
                      "push explicit context below replacement") ||
        !check_driver(cuCtxSetCurrent(primary),
                      "replace explicit top while retaining buried reference") ||
        !expect_current_context(primary, "current before noncurrent destroy"))
        goto cleanup;
    stale_explicit = explicit_context;
    if (!check_driver(cuCtxDestroy_v2(explicit_context),
                      "destroy explicit context while noncurrent"))
        goto cleanup;
    explicit_context = nullptr;
    if (!expect_current_context(primary,
                                "current after noncurrent context destruction"))
        goto cleanup;

    /* Destroying a noncurrent context leaves the stack intact, including
     * its buried handle. SetCurrent(NULL) exposes it by popping the top. */
    if (!check_driver(cuCtxSetCurrent(nullptr),
                      "SetCurrent(NULL) pops the current primary") ||
        !expect_current_context(stale_explicit, "destroyed context exposed after pop") ||
        !expect_driver_status(cuCtxGetDevice(&current_device),
                              CUDA_ERROR_CONTEXT_IS_DESTROYED,
                              "query device through destroyed current context") ||
        !check_driver(cuCtxPopCurrent_v2(&popped), "pop destroyed context handle") ||
        popped != stale_explicit ||
        !expect_current_context(primary, "primary restored after removing destroyed entry"))
        goto cleanup;
    popped = nullptr;
    if (!check_driver(cuCtxPopCurrent_v2(&popped), "pop final primary entry") ||
        popped != primary ||
        !expect_current_context(nullptr, "empty after final primary pop"))
        goto cleanup;
    if (!expect_current_context(nullptr, "current on empty context stack") ||
        !expect_driver_status(cuCtxGetDevice(&current_device),
                              CUDA_ERROR_INVALID_CONTEXT,
                              "cuCtxGetDevice on empty stack") ||
        !expect_driver_status(cuCtxGetDevice(nullptr), CUDA_ERROR_INVALID_VALUE,
                              "cuCtxGetDevice with null output") ||
        !expect_driver_status(cuCtxPopCurrent_v2(&popped),
                              CUDA_ERROR_INVALID_CONTEXT,
                              "pop empty context stack") ||
        !expect_driver_status(cuCtxPopCurrent_v2(nullptr),
                              CUDA_ERROR_INVALID_VALUE,
                              "pop with null output") ||
        !check_driver(cuCtxSetCurrent(nullptr), "SetCurrent(NULL) on empty stack") ||
        !expect_current_context(nullptr, "empty stack after SetCurrent(NULL)"))
        goto cleanup;

    /* Destroying the current context acts as one pop. Its duplicate
     * stays on the stack until removed and reports error 709 if used. */
    if (!check_driver(cuCtxSetCurrent(primary), "restore primary on empty stack") ||
        !check_driver(cuCtxCreate_v2(&explicit_context, 0, device),
                      "create explicit context for current destruction") ||
        !check_driver(cuCtxPushCurrent_v2(explicit_context),
                      "push duplicate before current destruction"))
        goto cleanup;
    stale_explicit = explicit_context;
    if (!check_driver(cuCtxDestroy_v2(explicit_context),
                      "destroy duplicated current explicit context"))
        goto cleanup;
    explicit_context = nullptr;
    if (!expect_current_context(stale_explicit, "destroy removes one current entry") ||
        !expect_driver_status(cuCtxGetDevice(&current_device),
                              CUDA_ERROR_CONTEXT_IS_DESTROYED,
                              "query device through destroyed duplicate") ||
        !check_driver(cuCtxPopCurrent_v2(&popped), "pop destroyed duplicate") ||
        popped != stale_explicit ||
        !expect_current_context(primary, "primary restored after popping the duplicate") ||
        !expect_driver_status(cuCtxPushCurrent_v2(stale_explicit),
                              CUDA_ERROR_INVALID_CONTEXT,
                              "push destroyed context handle") ||
        !expect_driver_status(cuCtxSetCurrent(stale_explicit),
                              CUDA_ERROR_INVALID_CONTEXT,
                              "set destroyed context handle") ||
        !expect_current_context(primary, "current after stale-handle rejection"))
        goto cleanup;

    passed = true;

cleanup:
    if (explicit_context)
        (void)cuCtxDestroy_v2(explicit_context);
    if (primary)
        (void)cuCtxSetCurrent(primary);
    if (passed)
        std::puts("PASS CUDA context stack: duplicate pushes/pops, SetCurrent replacement, "
                  "destroyed entries, empty-stack errors and device queries");
    else
        std::fprintf(stderr, "FAIL CUDA context stack regression\n");
    return passed;
}

static bool test_primary_explicit_context_and_stream_abi()
{
    CUdevice device = -1;
    CUcontext runtime_primary = nullptr;
    CUcontext retained_primary = nullptr;
    CUcontext explicit_context = nullptr;
    CUcontext current = nullptr;
    CUcontext stream_context = nullptr;
    CUstream driver_stream = nullptr;
    cudaStream_t runtime_stream = nullptr;
    CUgreenCtx green_context = reinterpret_cast<CUgreenCtx>(uintptr_t{1});
    unsigned int primary_flags = ~0u;
    int primary_active = 0;
    int ordinal = -1;
    unsigned long long primary_context_id = 0;
    unsigned long long explicit_context_id = 0;
    unsigned long long context_id = 0;
    void *legacy_entry = nullptr;
    void *versioned_entry = nullptr;
    void *direct_versioned_entry = nullptr;
    enum cudaDriverEntryPointQueryResult query_result =
        cudaDriverEntryPointSymbolNotFound;
    StreamGetCtxV1 get_ctx_v1 = nullptr;
    StreamGetCtxV2 get_ctx_v2 = nullptr;
    StreamGetCtxV2 get_ctx_v2_direct = nullptr;
    bool retained = false;
    bool passed = false;

    if (!check_driver(cuInit(0), "cuInit") ||
        !check_driver(cuCtxGetCurrent(&runtime_primary),
                      "cuCtxGetCurrent(runtime primary)") ||
        !runtime_primary ||
        !check_driver(cuDeviceGet(&device, 0), "cuDeviceGet"))
        goto cleanup;
    if (!check_driver(cuDevicePrimaryCtxRetain(&retained_primary, device),
                      "cuDevicePrimaryCtxRetain"))
        goto cleanup;
    retained = true;
    if (retained_primary != runtime_primary) {
        std::fprintf(stderr, "Runtime and Driver primary handles differ\n");
        goto cleanup;
    }

    if (!check_driver(cuDevicePrimaryCtxGetState(
                          device, &primary_flags, &primary_active),
                      "cuDevicePrimaryCtxGetState") ||
        primary_flags != CU_CTX_MAP_HOST || !primary_active ||
        !check(cudaStreamCreateWithFlags(&runtime_stream,
                                         cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags(context test)"))
        goto cleanup;
    if (!test_context_stack(runtime_primary, device))
        goto cleanup;
    driver_stream = reinterpret_cast<CUstream>(runtime_stream);

    query_result = cudaDriverEntryPointSymbolNotFound;
    if (!check(cudaGetDriverEntryPointByVersion(
                   "cuStreamGetCtx", &legacy_entry, 12000,
                   cudaEnableDefault, &query_result),
               "resolve CUDA 12.0 cuStreamGetCtx") ||
        query_result != cudaDriverEntryPointSuccess || !legacy_entry)
        goto cleanup;
    get_ctx_v1 = reinterpret_cast<StreamGetCtxV1>(legacy_entry);

    query_result = cudaDriverEntryPointSymbolNotFound;
    if (!check(cudaGetDriverEntryPointByVersion(
                   "cuStreamGetCtx", &versioned_entry, 12050,
                   cudaEnableDefault, &query_result),
               "resolve CUDA 12.5 cuStreamGetCtx") ||
        query_result != cudaDriverEntryPointSuccess || !versioned_entry ||
        versioned_entry == legacy_entry) {
        std::fprintf(stderr, "CUDA 12.5 resolver did not select the v2 ABI\n");
        goto cleanup;
    }
    get_ctx_v2 = reinterpret_cast<StreamGetCtxV2>(versioned_entry);

    query_result = cudaDriverEntryPointSymbolNotFound;
    if (!check(cudaGetDriverEntryPointByVersion(
                   "cuStreamGetCtx_v2", &direct_versioned_entry, 12050,
                   cudaEnableDefault, &query_result),
               "resolve cuStreamGetCtx_v2") ||
        query_result != cudaDriverEntryPointSuccess ||
        direct_versioned_entry != versioned_entry)
        goto cleanup;
    get_ctx_v2_direct = reinterpret_cast<StreamGetCtxV2>(direct_versioned_entry);

    if (!check_driver(cuStreamGetCtx(driver_stream, &stream_context),
                      "cuStreamGetCtx") ||
        stream_context != runtime_primary ||
        !check_driver(get_ctx_v1(driver_stream, &stream_context),
                      "resolved two-argument cuStreamGetCtx") ||
        stream_context != runtime_primary ||
        !check_driver(get_ctx_v2(driver_stream, &stream_context,
                                 &green_context),
                      "resolved three-argument cuStreamGetCtx") ||
        stream_context != runtime_primary || green_context != nullptr ||
        !check_driver(get_ctx_v2_direct(driver_stream, &stream_context,
                                       &green_context),
                      "resolved cuStreamGetCtx_v2") ||
        stream_context != runtime_primary || green_context != nullptr)
        goto cleanup;

    if (!check_driver(cuCtxCreate_v2(&explicit_context, 0, device),
                      "cuCtxCreate_v2(explicit)") ||
        !explicit_context || explicit_context == runtime_primary ||
        !check_driver(cuCtxGetId(runtime_primary, &primary_context_id),
                      "cuCtxGetId(noncurrent primary)") ||
        primary_context_id == 0 ||
        !check_driver(cuCtxGetId(explicit_context, &explicit_context_id),
                      "cuCtxGetId(explicit)") ||
        explicit_context_id == 0 ||
        explicit_context_id == primary_context_id ||
        !check_driver(cuStreamGetCtx(driver_stream, &stream_context),
                      "stream context while explicit context is current") ||
        stream_context != runtime_primary ||
        !check_driver(cuStreamGetCtx(nullptr, &stream_context),
                      "default stream context") ||
        stream_context != explicit_context)
        goto cleanup;

    if (!check_driver(cuCtxGetId(explicit_context, &context_id),
                      "cuCtxGetId(current explicit)") ||
        context_id != explicit_context_id ||
        !check_driver(cuCtxDestroy_v2(explicit_context),
                      "cuCtxDestroy_v2(current explicit)"))
        goto cleanup;
    explicit_context = nullptr;
    if (!check_driver(cuCtxGetCurrent(&current),
                      "current context after explicit destroy") ||
        current != runtime_primary ||
        !check_driver(cuStreamGetCtx(driver_stream, &stream_context),
                      "primary stream after explicit destroy") ||
        stream_context != runtime_primary)
        goto cleanup;

    if (!check(cudaStreamDestroy(runtime_stream),
               "cudaStreamDestroy(before final primary release)"))
        goto cleanup;
    runtime_stream = nullptr;
    if (!check_driver(cuDevicePrimaryCtxRelease_v2(device),
                      "cuDevicePrimaryCtxRelease_v2(extra retain)"))
        goto cleanup;
    retained = false;
    if (!check_driver(cuDevicePrimaryCtxRelease_v2(device),
                      "cuDevicePrimaryCtxRelease_v2(final retain)") ||
        !check_driver(cuDevicePrimaryCtxGetState(
                          device, &primary_flags, &primary_active),
                      "primary state with final release deferred") ||
        !primary_active ||
        !check_driver(cuCtxGetId(runtime_primary, &context_id),
                      "primary identity while final release is deferred") ||
        context_id != primary_context_id ||
        !check_driver(cuCtxSetCurrent(nullptr), "cuCtxSetCurrent(NULL)") ||
        !check_driver(cuCtxGetCurrent(&current),
                      "cuCtxGetCurrent after clearing") ||
        current != nullptr ||
        !expect_driver_status(cuCtxGetId(runtime_primary, &context_id),
                              CUDA_ERROR_INVALID_CONTEXT,
                              "primary handle after final stack pop") ||
        !check_driver(cuDevicePrimaryCtxGetState(
                          device, &primary_flags, &primary_active),
                      "primary state after final release") ||
        primary_active ||
        !check(cudaGetDevice(&ordinal), "cudaGetDevice(primary rebind)") ||
        ordinal != 0 ||
        !check_driver(cuCtxGetCurrent(&current),
                      "cuCtxGetCurrent after Runtime rebind") ||
        !current || current == runtime_primary)
        goto cleanup;
    runtime_primary = current;
    passed = true;

cleanup:
    if (explicit_context)
        (void)cuCtxDestroy_v2(explicit_context);
    if (runtime_primary)
        (void)cuCtxSetCurrent(runtime_primary);
    if (runtime_stream)
        (void)cudaStreamDestroy(runtime_stream);
    if (retained)
        (void)cuDevicePrimaryCtxRelease_v2(device);
    if (passed)
        std::puts("PASS primary/explicit contexts and CUDA 12.0/12.5 stream entry points");
    else
        std::fprintf(stderr, "FAIL primary/explicit context regression\n");
    return passed;
}

#define TRY(call)                                                             \
    do {                                                                      \
        if (!check((call), #call))                                             \
            goto cleanup;                                                     \
    } while (0)

static bool test_destroy_pending_work(const unsigned int *device_left,
                                      const unsigned int *device_right,
                                      const unsigned int *left,
                                      const unsigned int *right)
{
    enum { count = 129, storage_count = count + 2, block_size = 64 };
    const unsigned int sentinel = 0x45fedcabu;
    unsigned int initial[storage_count];
    unsigned int actual[storage_count];
    unsigned int *device_storage = nullptr;
    cudaStream_t pending_stream = nullptr;
    cudaStream_t stale_stream = nullptr;
    cudaEvent_t pending_event = nullptr;
    cudaEvent_t stale_event = nullptr;
    cudaEvent_t empty_event = nullptr;
    bool passed = false;

    for (unsigned int index = 0; index < storage_count; ++index)
        initial[index] = sentinel;

    do {
        TRY(cudaMalloc(&device_storage, sizeof(initial)));
        TRY(cudaMemcpy(device_storage, initial, sizeof(initial),
                       cudaMemcpyHostToDevice));
        TRY(cudaStreamCreateWithFlags(&pending_stream, cudaStreamNonBlocking));
        TRY(cudaEventCreateWithFlags(&pending_event, cudaEventDisableTiming));
        TRY(cudaEventCreateWithFlags(&empty_event, cudaEventDisableTiming));

        if (cudaEventQuery(empty_event) != cudaSuccess) {
            std::fprintf(stderr, "querying an unrecorded event did not succeed\n");
            goto cleanup;
        }
        TRY(cudaStreamWaitEvent(pending_stream, empty_event, 0));
        TRY(cudaEventRecord(empty_event, pending_stream));

        vector_add<<<dim3((count + block_size - 1) / block_size),
                     dim3(block_size), 0, pending_stream>>>(
            device_left, device_right, device_storage + 1, count);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(pending_event, pending_stream));

        stale_stream = pending_stream;
        stale_event = pending_event;
        TRY(cudaStreamDestroy(pending_stream));
        pending_stream = nullptr;
        TRY(cudaEventDestroy(pending_event));
        pending_event = nullptr;

        if (cudaStreamQuery(stale_stream) != cudaErrorInvalidResourceHandle) {
            std::fprintf(stderr, "query of a destroyed stream was not rejected\n");
            goto cleanup;
        }
        if (cudaEventQuery(stale_event) != cudaErrorInvalidResourceHandle) {
            std::fprintf(stderr, "query of a destroyed event was not rejected\n");
            goto cleanup;
        }
        TRY(cudaEventDestroy(empty_event));
        empty_event = nullptr;

        /* The work was queued before its stream and event were destroyed.
         * Wait at device scope, then verify the write and both guards. */
        TRY(cudaDeviceSynchronize());
        TRY(cudaMemcpy(actual, device_storage, sizeof(actual),
                       cudaMemcpyDeviceToHost));
        if (actual[0] != sentinel || actual[count + 1] != sentinel) {
            std::fprintf(stderr, "destroyed stream work overwrote its guards\n");
            goto cleanup;
        }
        for (unsigned int index = 0; index < count; ++index) {
            const unsigned int expected = left[index] + right[index];
            if (actual[index + 1] != expected) {
                std::fprintf(stderr,
                             "destroyed stream result at %u: expected %08x got %08x\n",
                             index, expected, actual[index + 1]);
                goto cleanup;
            }
        }
        passed = true;
    } while (false);

    if (passed)
        std::printf("PASS stream/event destruction with pending work, empty-event query, "
                    "stale-handle checks, %u results and guards\n", count);

cleanup:
    (void)cudaDeviceSynchronize();
    if (empty_event) (void)cudaEventDestroy(empty_event);
    if (pending_event) (void)cudaEventDestroy(pending_event);
    if (pending_stream) (void)cudaStreamDestroy(pending_stream);
    if (device_storage) (void)cudaFree(device_storage);
    (void)stale_stream;
    (void)stale_event;
    return passed;
}

int main()
{
    enum { count = 257, block_size = 64, guard_count = count + 2 };
    const unsigned int sentinel = 0x7abcdeffu;
    unsigned int left[count];
    unsigned int right[count];
    unsigned int temporary[guard_count];
    unsigned int output[guard_count];
    unsigned int *device_left = nullptr;
    unsigned int *device_right = nullptr;
    unsigned int *device_temporary = nullptr;
    unsigned int *device_output = nullptr;
    cudaStream_t first_stream = nullptr;
    cudaStream_t second_stream = nullptr;
    cudaStream_t invalid_stream = nullptr;
    cudaEvent_t dependency = nullptr;
    cudaEvent_t completion = nullptr;
    cudaEvent_t timed_start = nullptr;
    cudaEvent_t timed_stop = nullptr;
    cudaEvent_t invalid_event = nullptr;
    cudaError_t error;
    unsigned int stream_flags = 0;
    float elapsed_ms = -1.0f;
    int result = 1;
    bool passed = false;
    bool observed_not_ready = false;
    unsigned int poll_index;

    for (unsigned int index = 0; index < count; ++index) {
        left[index] = 0x12340001u + index * 2654435761u;
        right[index] = (index ^ 0x87654321u) * 17u;
    }
    for (unsigned int index = 0; index < guard_count; ++index) {
        temporary[index] = sentinel;
        output[index] = sentinel;
    }

    do {
        TRY(cudaSetDevice(0));
        if (!test_primary_explicit_context_and_stream_abi())
            goto cleanup;
        TRY(cudaStreamCreateWithFlags(&first_stream, cudaStreamNonBlocking));
        TRY(cudaStreamCreateWithFlags(&second_stream, cudaStreamNonBlocking));
        TRY(cudaStreamGetFlags(first_stream, &stream_flags));
        if (stream_flags != cudaStreamNonBlocking) {
            std::fprintf(stderr, "first stream flags are %u\n", stream_flags);
            goto cleanup;
        }
        TRY(cudaStreamGetFlags(second_stream, &stream_flags));
        if (stream_flags != cudaStreamNonBlocking) {
            std::fprintf(stderr, "second stream flags are %u\n", stream_flags);
            goto cleanup;
        }
        TRY(cudaEventCreateWithFlags(&dependency, cudaEventDisableTiming));
        TRY(cudaEventCreateWithFlags(&completion, cudaEventDisableTiming));
        TRY(cudaEventCreate(&timed_start));
        TRY(cudaEventCreateWithFlags(&timed_stop, cudaEventBlockingSync));
        if (cudaEventElapsedTime_v2(&elapsed_ms, timed_start, timed_stop) !=
            cudaErrorInvalidResourceHandle || elapsed_ms != -1.0f) {
            std::fprintf(stderr, "unrecorded Runtime events changed the output or status\n");
            goto cleanup;
        }
        if (cudaGetLastError() != cudaErrorInvalidResourceHandle)
            goto cleanup;

        TRY(cudaMalloc(&device_left, sizeof(left)));
        TRY(cudaMalloc(&device_right, sizeof(right)));
        TRY(cudaMalloc(&device_temporary, sizeof(temporary)));
        TRY(cudaMalloc(&device_output, sizeof(output)));
        TRY(cudaMemcpy(device_left, left, sizeof(left), cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(device_right, right, sizeof(right), cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(device_temporary, temporary, sizeof(temporary),
                           cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(device_output, output, sizeof(output),
                           cudaMemcpyHostToDevice));

        TRY(cudaEventRecord(timed_start, first_stream));
        vector_add<<<dim3((count + block_size - 1) / block_size),
                     dim3(block_size), 0, first_stream>>>(
            device_left, device_right, device_temporary + 1, count);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(dependency, first_stream));
        /* A nonblocking stream alone cannot introduce a dependency into an
         * otherwise empty legacy default stream. */
        TRY(cudaStreamQuery(nullptr));

        TRY(cudaStreamWaitEvent(second_stream, dependency, 0));
        vector_add<<<dim3((count + block_size - 1) / block_size),
                     dim3(block_size), 0, second_stream>>>(
            device_temporary + 1, device_right, device_output + 1, count);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(completion, second_stream));
        TRY(cudaEventRecord(timed_stop, second_stream));

        /* Re-record the dependency after the wait has been queued. The
         * already submitted wait must still refer to the earlier record. */
        TRY(cudaEventRecord(dependency, first_stream));

        error = cudaStreamQuery(first_stream);
        if (!check_query(error, "cudaStreamQuery(first_stream)"))
            goto cleanup;
        error = cudaStreamQuery(second_stream);
        if (!check_query(error, "cudaStreamQuery(second_stream)"))
            goto cleanup;
        error = cudaEventQuery(dependency);
        if (!check_query(error, "cudaEventQuery(dependency)"))
            goto cleanup;
        error = cudaEventQuery(completion);
        if (!check_query(error, "cudaEventQuery(completion)"))
            goto cleanup;

        if (cudaStreamCreateWithFlags(&invalid_stream, 0x80000000u) !=
            cudaErrorInvalidValue) {
            std::fprintf(stderr, "stream creation accepted an unknown flag bit\n");
            if (invalid_stream) (void)cudaStreamDestroy(invalid_stream);
            goto cleanup;
        }
        if (cudaEventCreateWithFlags(&invalid_event,
                                     cudaEventInterprocess | cudaEventDisableTiming) !=
            cudaErrorNotSupported) {
            std::fprintf(stderr,
                         "event creation did not report unsupported interprocess flag\n");
            if (invalid_event) (void)cudaEventDestroy(invalid_event);
            goto cleanup;
        }
        if (cudaEventCreateWithFlags(&invalid_event, 0x80000000u) !=
            cudaErrorInvalidValue) {
            std::fprintf(stderr, "event creation accepted an unknown flag bit\n");
            if (invalid_event) (void)cudaEventDestroy(invalid_event);
            goto cleanup;
        }

        /* A failed stream creation sets the thread's sticky error. Ready and
         * unfinished polling results must leave it unchanged. */
        if (cudaPeekAtLastError() != cudaErrorInvalidValue) {
            std::fprintf(stderr, "invalid flag did not set the sticky error\n");
            goto cleanup;
        }
        for (poll_index = 0; poll_index < 64; ++poll_index) {
            error = cudaStreamQuery(first_stream);
            if (!check_query(error, "repeated cudaStreamQuery(first_stream)"))
                goto cleanup;
            if (error == cudaErrorNotReady)
                observed_not_ready = true;
            if (cudaPeekAtLastError() != cudaErrorInvalidValue) {
                std::fprintf(stderr, "stream polling replaced the sticky error\n");
                goto cleanup;
            }

            error = cudaEventQuery(completion);
            if (!check_query(error, "repeated cudaEventQuery(completion)"))
                goto cleanup;
            if (error == cudaErrorNotReady)
                observed_not_ready = true;
            if (cudaPeekAtLastError() != cudaErrorInvalidValue) {
                std::fprintf(stderr, "event polling replaced the sticky error\n");
                goto cleanup;
            }
        }
        if (cudaGetLastError() != cudaErrorInvalidValue ||
            cudaPeekAtLastError() != cudaSuccess) {
            std::fprintf(stderr,
                         "cudaGetLastError did not return and clear the sticky error\n");
            goto cleanup;
        }
        error = cudaStreamQuery(second_stream);
        if (!check_query(error, "cudaStreamQuery after clearing sticky error") ||
            cudaPeekAtLastError() != cudaSuccess) {
            std::fprintf(stderr,
                         "stream polling set an error after cudaGetLastError\n");
            goto cleanup;
        }

        TRY(cudaEventSynchronize(completion));
        TRY(cudaEventSynchronize(dependency));
        TRY(cudaStreamSynchronize(first_stream));
        TRY(cudaStreamSynchronize(second_stream));

        if (cudaStreamQuery(first_stream) != cudaSuccess ||
            cudaStreamQuery(second_stream) != cudaSuccess ||
            cudaEventQuery(dependency) != cudaSuccess ||
            cudaEventQuery(completion) != cudaSuccess) {
            std::fprintf(stderr, "a synchronized stream or event is not complete\n");
            goto cleanup;
        }

        TRY(cudaEventElapsedTime_v2(&elapsed_ms, timed_start, timed_stop));
        if (!std::isfinite(elapsed_ms) || elapsed_ms <= 0.0f) {
            std::fprintf(stderr, "invalid cross-stream interval: %f ms\n", elapsed_ms);
            goto cleanup;
        }

        TRY(cudaMemcpy(temporary, device_temporary, sizeof(temporary),
                           cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(output, device_output, sizeof(output),
                           cudaMemcpyDeviceToHost));

        if (temporary[0] != sentinel || temporary[count + 1] != sentinel ||
            output[0] != sentinel || output[count + 1] != sentinel) {
            std::fprintf(stderr, "a vector kernel overwrote its guard words\n");
            goto cleanup;
        }
        for (unsigned int index = 0; index < count; ++index) {
            const unsigned int expected_temporary = left[index] + right[index];
            const unsigned int expected_output = expected_temporary + right[index];
            if (temporary[index + 1] != expected_temporary ||
                output[index + 1] != expected_output) {
                std::fprintf(stderr,
                             "index=%u intermediate=%08x/%08x output=%08x/%08x\n",
                             index, expected_temporary, temporary[index + 1],
                             expected_output, output[index + 1]);
                goto cleanup;
            }
        }

        if (cudaGetLastError() != cudaSuccess) {
            std::fprintf(stderr, "unexpected last error after the timing check\n");
            goto cleanup;
        }
        if (!test_destroy_pending_work(device_left, device_right, left, right))
            goto cleanup;

        if (cudaStreamDestroy(first_stream) != cudaSuccess) {
            std::fprintf(stderr, "stream destroy failed\n");
            goto cleanup;
        }
        first_stream = nullptr;
        if (cudaStreamDestroy(second_stream) != cudaSuccess) {
            std::fprintf(stderr, "stream destroy failed\n");
            goto cleanup;
        }
        second_stream = nullptr;
        if (cudaEventDestroy(dependency) != cudaSuccess) {
            std::fprintf(stderr, "event destroy failed\n");
            goto cleanup;
        }
        dependency = nullptr;
        if (cudaEventDestroy(completion) != cudaSuccess) {
            std::fprintf(stderr, "event destroy failed\n");
            goto cleanup;
        }
        completion = nullptr;
        if (cudaEventDestroy(timed_start) != cudaSuccess) {
            std::fprintf(stderr, "event destroy failed\n");
            goto cleanup;
        }
        timed_start = nullptr;
        if (cudaEventDestroy(timed_stop) != cudaSuccess) {
            std::fprintf(stderr, "event destroy failed\n");
            goto cleanup;
        }
        timed_stop = nullptr;
        passed = true;
    } while (false);

    if (passed) {
        std::printf("PASS CUDA streams/events: %u dependent elements, event re-record, "
                    "sticky-error-safe polling%s, synchronization, guards, "
                    "GPU cross-stream interval %.6f ms\n", count,
                    observed_not_ready ? " including NOT_READY" : "", elapsed_ms);
        result = 0;
    }

cleanup:
    /* Synchronize before releasing allocations, including after an early
     * assertion failure with work still queued. */
    if (cudaDeviceSynchronize() != cudaSuccess)
        result = 1;
    if (device_output) (void)cudaFree(device_output);
    if (device_temporary) (void)cudaFree(device_temporary);
    if (device_right) (void)cudaFree(device_right);
    if (device_left) (void)cudaFree(device_left);
    if (first_stream) (void)cudaStreamDestroy(first_stream);
    if (second_stream) (void)cudaStreamDestroy(second_stream);
    if (dependency) (void)cudaEventDestroy(dependency);
    if (completion) (void)cudaEventDestroy(completion);
    if (timed_start) (void)cudaEventDestroy(timed_start);
    if (timed_stop) (void)cudaEventDestroy(timed_stop);
    return result;
}
