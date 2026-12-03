#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
    kVectorCount = 64,
    kAsyncBytes = 256,
    kOrdinaryBytes = 512
};

typedef struct DriverObjects {
    CUdeviceptr a;
    CUdeviceptr b;
    CUdeviceptr output;
    CUstream stream;
    CUevent event;
    CUmodule module;
} DriverObjects;

static const char *current_case;

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t status_ = (call);                                          \
        if (status_ != cudaSuccess) {                                          \
            fprintf(stderr, "FAIL %s: %s returned CUDA %d (%s)\n",           \
                    current_case, #call, (int)status_,                         \
                    cudaGetErrorString(status_));                              \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define CHECK_DRIVER(call)                                                     \
    do {                                                                       \
        CUresult status_ = (call);                                             \
        if (status_ != CUDA_SUCCESS) {                                         \
            fprintf(stderr, "FAIL %s: %s returned CUDA Driver %d\n",         \
                    current_case, #call, (int)status_);                        \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define REQUIRE(condition, message)                                            \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "FAIL %s: %s\n", current_case, message);         \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

static int driver_objects_execute(DriverObjects *objects, unsigned seed)
{
    unsigned host_a[kVectorCount];
    unsigned host_b[kVectorCount];
    unsigned host_output[kVectorCount];
    unsigned *a_arg = NULL, *b_arg = NULL, *output_arg = NULL;
    unsigned count = kVectorCount;
    void *arguments[4];
    CUfunction function = NULL;
    CUresult result;

    for (unsigned i = 0; i < kVectorCount; ++i) {
        host_a[i] = seed + i;
        host_b[i] = seed * 3 + i * 2;
        host_output[i] = 0;
    }

    result = cuMemcpyHtoD_v2(objects->a, host_a, sizeof(host_a));
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuMemcpyHtoD_v2(objects->b, host_b, sizeof(host_b));
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuModuleGetFunction(&function, objects->module, "vector_add");
    if (result != CUDA_SUCCESS)
        goto failed;

    a_arg = (unsigned *)(uintptr_t)objects->a;
    b_arg = (unsigned *)(uintptr_t)objects->b;
    output_arg = (unsigned *)(uintptr_t)objects->output;
    arguments[0] = &a_arg;
    arguments[1] = &b_arg;
    arguments[2] = &output_arg;
    arguments[3] = &count;
    result = cuLaunchKernel(function, 1, 1, 1, kVectorCount, 1, 1, 0,
                            objects->stream, arguments, NULL);
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuEventRecord(objects->event, objects->stream);
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuEventSynchronize(objects->event);
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuMemcpyDtoH_v2(host_output, objects->output, sizeof(host_output));
    if (result != CUDA_SUCCESS)
        goto failed;
    for (unsigned i = 0; i < kVectorCount; ++i) {
        if (host_output[i] != host_a[i] + host_b[i])
            goto failed;
    }
    return 1;

failed:
    fprintf(stderr, "FAIL %s: driver vector execution failed (%d)\n",
            current_case, (int)result);
    return 0;
}

static int driver_objects_create(DriverObjects *objects, const char *cubin,
                                 CUstream stream, unsigned seed)
{
    CUresult result;

    memset(objects, 0, sizeof(*objects));
    objects->stream = stream;
    result = cuMemAlloc_v2(&objects->a, kVectorCount * sizeof(unsigned));
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuMemAlloc_v2(&objects->b, kVectorCount * sizeof(unsigned));
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuMemAlloc_v2(&objects->output, kVectorCount * sizeof(unsigned));
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuModuleLoad(&objects->module, cubin);
    if (result != CUDA_SUCCESS)
        goto failed;
    result = cuEventCreate(&objects->event, CU_EVENT_DISABLE_TIMING);
    if (result != CUDA_SUCCESS)
        goto failed;
    if (!driver_objects_execute(objects, seed))
        return 0;
    return 1;

failed:
    fprintf(stderr, "FAIL %s: driver vector resource creation failed (%d)\n",
            current_case, (int)result);
    return 0;
}

static void driver_objects_destroy(DriverObjects *objects)
{
    if (objects->event)
        (void)cuEventDestroy_v2(objects->event);
    if (objects->module)
        (void)cuModuleUnload(objects->module);
    if (objects->output)
        (void)cuMemFree_v2(objects->output);
    if (objects->b)
        (void)cuMemFree_v2(objects->b);
    if (objects->a)
        (void)cuMemFree_v2(objects->a);
    if (objects->stream)
        (void)cuStreamDestroy_v2(objects->stream);
    memset(objects, 0, sizeof(*objects));
}

static int address_is_gone(CUdeviceptr pointer)
{
    CUdeviceptr base = 0;
    size_t bytes = 0;
    return cuMemGetAddressRange_v2(&base, &bytes, pointer) == CUDA_ERROR_INVALID_VALUE;
}

static CUresult resolve_primary_reset(int version, int direct_v2, CUdevice device)
{
    void *address = NULL;
    CUdriverProcAddressQueryResult query = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    const char *symbol = direct_v2 ? "cuDevicePrimaryCtxReset_v2" :
                                     "cuDevicePrimaryCtxReset";
    CUresult (*reset)(CUdevice);

    if (cuGetProcAddress_v2(symbol, &address, version, 0, &query) != CUDA_SUCCESS ||
        query != CU_GET_PROC_ADDRESS_SUCCESS || !address) {
        fprintf(stderr, "FAIL %s: could not resolve %s at CUDA API %d\n",
                current_case, symbol, version);
        return CUDA_ERROR_NOT_FOUND;
    }
    reset = (CUresult (*)(CUdevice))address;
    return reset(device);
}

static int run_primary_driver_reset(const char *cubin, int use_alias)
{
    CUdevice device;
    CUcontext retained = NULL, current = NULL;
    CUstream stale_stream = NULL, new_stream = NULL;
    void *stale_ordinary = NULL;
    CUdeviceptr stale_runtime_pointer = 0, old_address = 0;
    DriverObjects stale_objects = {0}, new_objects = {0};
    unsigned flags = 0;
    int active = 0;
    int passed = 0, reset_done = 0;

    current_case = use_alias ? "Driver primary reset alias" :
                               "Driver primary reset v2";
    CHECK_DRIVER(cuDeviceGet(&device, 0));
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_DRIVER(cuDevicePrimaryCtxRetain(&retained, device));
    CHECK_CUDA(cudaMalloc(&stale_ordinary, kOrdinaryBytes));
    stale_runtime_pointer = (CUdeviceptr)(uintptr_t)stale_ordinary;
    CHECK_DRIVER(cuStreamCreate(&stale_stream, CU_STREAM_NON_BLOCKING));
    REQUIRE(driver_objects_create(&stale_objects, cubin, stale_stream, 9),
            "pre-reset driver allocations and vector kernel");

    if (use_alias)
        CHECK_DRIVER(resolve_primary_reset(10020, 0, device));
    else
        CHECK_DRIVER(resolve_primary_reset(12000, 1, device));
    reset_done = 1;
    old_address = stale_runtime_pointer;
    memset(&stale_objects, 0, sizeof(stale_objects));
    stale_stream = NULL;
    stale_runtime_pointer = 0;
    stale_ordinary = NULL;

    /* Reset retires the old primary-context token. A Runtime call lazily
     * activates a new primary context before querying the old address. */
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_DRIVER(cuDevicePrimaryCtxGetState(device, &flags, &active));
    REQUIRE(active, "a post-reset Runtime call must reactivate the primary context");
    REQUIRE(address_is_gone(old_address),
            "reset must remove the old primary-context allocation");
    CHECK_DRIVER(cuCtxGetCurrent(&current));
    REQUIRE(current != NULL, "reset must leave a usable current context");
    CHECK_DRIVER(cuStreamCreate(&new_stream, CU_STREAM_NON_BLOCKING));
    REQUIRE(driver_objects_create(&new_objects, cubin, new_stream, 17),
            "fresh primary-context resources must execute after reset");

    /* NVIDIA leaves post-reset use of stale opaque handles undefined.
     * Keep the stale values out of all later API calls. */
    driver_objects_destroy(&new_objects);
    new_stream = NULL;
    CHECK_DRIVER(cuDevicePrimaryCtxRelease_v2(device));
    CHECK_CUDA(cudaDeviceReset());
    CHECK_DRIVER(cuDevicePrimaryCtxGetState(device, &flags, &active));
    REQUIRE(!active, "releasing both primary-context owners must make it inactive");
    puts(use_alias ? "PASS cuDevicePrimaryCtxReset alias, retained context and reinitialization" :
                     "PASS cuDevicePrimaryCtxReset_v2, retained context and reinitialization");
    passed = 1;

cleanup:
    if (passed)
        return 1;
    /* After a successful reset, new_objects is the only resource set that
     * can safely be destroyed. Before reset, the original context owns all
     * stale_objects and cuDevicePrimaryCtxReset cleans them up. */
    if (new_objects.module || new_objects.a || new_objects.b || new_objects.output ||
        new_objects.stream || new_objects.event)
        driver_objects_destroy(&new_objects);
    if (!reset_done &&
        (stale_objects.module || stale_objects.a || stale_objects.b ||
         stale_objects.output || stale_objects.event))
        driver_objects_destroy(&stale_objects);
    if (new_stream)
        (void)cuStreamDestroy_v2(new_stream);
    if (retained) {
        if (!reset_done && stale_ordinary)
            (void)cudaFree(stale_ordinary);
        (void)cuDevicePrimaryCtxRelease_v2(device);
        (void)cudaDeviceReset();
    }
    return 0;
}

static int run_runtime_primary_reset(void)
{
    cudaStream_t stream = NULL, fresh_stream = NULL;
    cudaEvent_t event = NULL, fresh_event = NULL;
    cudaMemPool_t custom_pool = NULL;
    struct cudaMemPoolProps pool_props = {0};
    CUdevice device;
    CUcontext temporary_context = NULL, popped_context = NULL;
    void *ordinary = NULL, *fresh = NULL;
    void *async_default = NULL, *async_pool = NULL;
    unsigned char input_default[kAsyncBytes], input_pool[kAsyncBytes];
    unsigned char output[kAsyncBytes];
    CUdeviceptr old_address;
    int reset_done = 0;
    int passed = 0;

    current_case = "Runtime primary reset preserves async allocations";
    for (size_t i = 0; i < kAsyncBytes; ++i) {
        input_default[i] = 0x31;
        input_pool[i] = 0x72;
    }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMalloc(&ordinary, kOrdinaryBytes));
    old_address = (CUdeviceptr)(uintptr_t)ordinary;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    pool_props.allocType = cudaMemAllocationTypePinned;
    pool_props.handleTypes = cudaMemHandleTypeNone;
    pool_props.location.type = cudaMemLocationTypeDevice;
    pool_props.location.id = 0;
    CHECK_CUDA(cudaMemPoolCreate(&custom_pool, &pool_props));
    CHECK_CUDA(cudaMallocAsync(&async_default, kAsyncBytes, stream));
    CHECK_CUDA(cudaMallocFromPoolAsync(&async_pool, kAsyncBytes, custom_pool, stream));
    CHECK_CUDA(cudaMemcpyAsync(async_default, input_default, kAsyncBytes,
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(async_pool, input_pool, kAsyncBytes,
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaEventRecord(event, stream));

    CHECK_CUDA(cudaDeviceReset());
    reset_done = 1;
    ordinary = NULL;
    stream = NULL;
    event = NULL;
    /* The old stream and event were invalidated. Do not pass stale handles
     * to later APIs. Exercise an unrelated explicit-context push/pop/destroy
     * before Runtime reinitializes the primary context and reads the retained
     * pool allocations. */
    CHECK_DRIVER(cuDeviceGet(&device, 0));
    CHECK_DRIVER(cuCtxCreate_v2(&temporary_context, 0, device));
    CHECK_DRIVER(cuCtxPopCurrent_v2(&popped_context));
    REQUIRE(popped_context == temporary_context,
            "temporary explicit context must pop from the current stack");
    CHECK_DRIVER(cuCtxDestroy_v2(temporary_context));
    temporary_context = NULL;
    CHECK_CUDA(cudaSetDevice(0));
    REQUIRE(address_is_gone(old_address),
            "Runtime reset must invalidate ordinary primary-context allocations");
    CHECK_CUDA(cudaMemcpy(output, async_default, kAsyncBytes, cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(output, input_default, kAsyncBytes) == 0,
            "cudaMallocAsync allocation must survive Runtime reset");
    CHECK_CUDA(cudaMemcpy(output, async_pool, kAsyncBytes, cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(output, input_pool, kAsyncBytes) == 0,
            "cudaMallocFromPoolAsync allocation must survive Runtime reset");
    CHECK_CUDA(cudaFreeAsync(async_default, NULL));
    async_default = NULL;
    CHECK_CUDA(cudaFreeAsync(async_pool, NULL));
    async_pool = NULL;
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemPoolDestroy(custom_pool));
    custom_pool = NULL;

    CHECK_CUDA(cudaMalloc(&fresh, kOrdinaryBytes));
    CHECK_CUDA(cudaMemset(fresh, 0xa6, kOrdinaryBytes));
    CHECK_CUDA(cudaMemcpy(output, fresh, sizeof(output), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < sizeof(output); ++i)
        REQUIRE(output[i] == 0xa6, "Runtime must reinitialize after reset");
    CHECK_CUDA(cudaStreamCreateWithFlags(&fresh_stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&fresh_event, cudaEventDisableTiming));
    CHECK_CUDA(cudaFree(fresh));
    fresh = NULL;

    /* The old stream and event were invalidated by reset. Do not pass either
     * stale handle to another API call. */
    puts("PASS cudaDeviceReset invalidates ordinary resources, preserves async pool allocations, and reinitializes");
    passed = 1;

cleanup:
    if (fresh_event)
        (void)cudaEventDestroy(fresh_event);
    if (fresh_stream)
        (void)cudaStreamDestroy(fresh_stream);
    if (fresh)
        (void)cudaFree(fresh);
    if (passed)
        return 1;
    /* If reset did not run, these objects are live. If it did run and a
     * later assertion failed, don't touch the stale runtime handles. */
    if (!reset_done) {
        (void)cudaDeviceReset();
        ordinary = NULL;
        stream = NULL;
        event = NULL;
    }
    if (async_default)
        (void)cudaFreeAsync(async_default, NULL);
    if (async_pool)
        (void)cudaFreeAsync(async_pool, NULL);
    if (async_default || async_pool)
        (void)cudaDeviceSynchronize();
    if (custom_pool)
        (void)cudaMemPoolDestroy(custom_pool);
    if (temporary_context)
        (void)cuCtxDestroy_v2(temporary_context);
    return 0;
}

static int run_runtime_thread_exit(void)
{
    void *old_memory = NULL, *new_memory = NULL;
    CUdeviceptr old_address = 0;
    int passed = 0;

    current_case = "cudaThreadExit Runtime alias";
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMalloc(&old_memory, kOrdinaryBytes));
    old_address = (CUdeviceptr)(uintptr_t)old_memory;
    CHECK_CUDA(cudaThreadExit());
    old_memory = NULL;
    CHECK_CUDA(cudaSetDevice(0));
    REQUIRE(address_is_gone(old_address),
            "cudaThreadExit must clean up Runtime ordinary allocations");
    CHECK_CUDA(cudaMalloc(&new_memory, kOrdinaryBytes));
    CHECK_CUDA(cudaMemset(new_memory, 0x3c, kOrdinaryBytes));
    CHECK_CUDA(cudaFree(new_memory));
    new_memory = NULL;
    puts("PASS cudaThreadExit alias resets Runtime state and permits reinitialization");
    passed = 1;
cleanup:
    if (new_memory)
        (void)cudaFree(new_memory);
    if (!passed && old_memory)
        (void)cudaDeviceReset();
    return passed;
}

static int run_runtime_reset_explicit(const char *cubin)
{
    CUdevice device;
    CUcontext explicit_context = NULL, current = NULL;
    CUstream stream = NULL;
    DriverObjects objects = {0};
    void *runtime_memory = NULL, *fresh_runtime_memory = NULL;
    CUdeviceptr base = 0;
    size_t bytes = 0;
    int passed = 0, reset_done = 0;

    current_case = "cudaDeviceReset with explicit Driver context current";
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_DRIVER(cuDeviceGet(&device, 0));
    CHECK_DRIVER(cuCtxCreate_v2(&explicit_context, 0, device));
    CHECK_DRIVER(cuCtxGetCurrent(&current));
    REQUIRE(current == explicit_context, "explicit context must be current");
    CHECK_DRIVER(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    REQUIRE(driver_objects_create(&objects, cubin, stream, 23),
            "explicit-context Driver objects must work before reset");
    CHECK_CUDA(cudaMalloc(&runtime_memory, kOrdinaryBytes));

    CHECK_CUDA(cudaDeviceReset());
    reset_done = 1;
    runtime_memory = NULL;
    CHECK_DRIVER(cuCtxGetCurrent(&current));
    REQUIRE(current == explicit_context,
            "Runtime reset must preserve the current explicit Driver context");
    CHECK_DRIVER(cuMemGetAddressRange_v2(&base, &bytes, objects.a));
    REQUIRE(base != 0 && bytes >= kVectorCount * sizeof(unsigned),
            "Runtime reset must preserve explicit-context Driver allocations");
    REQUIRE(driver_objects_execute(&objects, 31),
            "explicit-context stream, event and module must survive Runtime reset");
    CHECK_CUDA(cudaMalloc(&fresh_runtime_memory, kOrdinaryBytes));
    CHECK_CUDA(cudaMemset(fresh_runtime_memory, 0x54, kOrdinaryBytes));
    CHECK_CUDA(cudaFree(fresh_runtime_memory));
    fresh_runtime_memory = NULL;
    driver_objects_destroy(&objects);
    stream = NULL;
    CHECK_DRIVER(cuCtxDestroy_v2(explicit_context));
    explicit_context = NULL;
    CHECK_CUDA(cudaDeviceReset());
    puts("PASS cudaDeviceReset on an explicit context preserves Driver resources and reinitializes Runtime");
    passed = 1;

cleanup:
    if (fresh_runtime_memory)
        (void)cudaFree(fresh_runtime_memory);
    if (!reset_done && (objects.module || objects.a || objects.b || objects.output ||
                        objects.stream || objects.event))
        driver_objects_destroy(&objects);
    if (!reset_done && stream)
        (void)cuStreamDestroy_v2(stream);
    if (explicit_context) {
        (void)cudaDeviceReset();
        (void)cuCtxDestroy_v2(explicit_context);
    } else if (runtime_memory) {
        (void)cudaFree(runtime_memory);
    }
    return passed;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s <vector_add.sm_86.cubin>\n", argv[0]);
        return 2;
    }
    if (cuInit(0) != CUDA_SUCCESS) {
        fputs("FAIL cuInit\n", stderr);
        return 1;
    }
    if (!run_primary_driver_reset(argv[1], 0) ||
        !run_primary_driver_reset(argv[1], 1) ||
        !run_runtime_primary_reset() ||
        !run_runtime_thread_exit() ||
        !run_runtime_reset_explicit(argv[1]))
        return 1;
    puts("PASS CUDA device reset hardware regression");
    return 0;
}
