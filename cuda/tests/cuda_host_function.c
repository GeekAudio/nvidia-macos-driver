#include <cuda.h>
#include <cuda_runtime_api.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { bytes = 513, before_value = 0x34, after_value = 0xa7 };

#define CHECK(expr, wanted) do { \
    int result = (int)(expr); \
    if (result != (int)(wanted)) { \
        fprintf(stderr, "%s returned %d, expected %d\n", #expr, result, (int)(wanted)); \
        return 1; \
    } \
} while (0)
#define RT(expr) CHECK(expr, cudaSuccess)
#define DR(expr) CHECK(expr, CUDA_SUCCESS)

struct callback_data {
    unsigned char *device_readback;
    atomic_bool started, release, timed_out;
    atomic_uint calls;
    bool readback_correct;
};

static bool wait_for_flag(const atomic_bool *flag)
{
    const struct timespec delay = {.tv_nsec = 1000000};
    for (int i = 0; i < 3000; ++i) {
        if (atomic_load_explicit(flag, memory_order_acquire))
            return true;
        nanosleep(&delay, NULL);
    }
    return false;
}

static void block_host_function(void *opaque)
{
    struct callback_data *data = opaque;
    atomic_store_explicit(&data->started, true, memory_order_release);
    if (!wait_for_flag(&data->release))
        atomic_store_explicit(&data->timed_out, true, memory_order_relaxed);
    atomic_fetch_add_explicit(&data->calls, 1, memory_order_relaxed);
}

static void verify_previous_gpu_work(void *opaque)
{
    struct callback_data *data = opaque;
    data->readback_correct = true;
    for (size_t i = 0; i < bytes; ++i)
        if (data->device_readback[i] != before_value)
            data->readback_correct = false;
    block_host_function(opaque);
}

static void count_callback(void *opaque)
{
    atomic_fetch_add_explicit((atomic_uint *)opaque, 1, memory_order_relaxed);
}

struct event_wait {
    cudaEvent_t event;
    atomic_bool waiting, done;
    cudaError_t result;
};

static void *synchronize_event(void *opaque)
{
    struct event_wait *wait = opaque;
    wait->result = cudaSetDevice(0);
    if (wait->result == cudaSuccess) {
        atomic_store_explicit(&wait->waiting, true, memory_order_release);
        wait->result = cudaEventSynchronize(wait->event);
    }
    atomic_store_explicit(&wait->done, true, memory_order_release);
    return NULL;
}

static int check_event_wait_progress(cudaEvent_t event, struct callback_data *callback)
{
    struct event_wait wait = {.event = event};
    pthread_t worker;
    if (pthread_create(&worker, NULL, synchronize_event, &wait) != 0) {
        atomic_store_explicit(&callback->release, true, memory_order_release);
        return 1;
    }
    bool started = wait_for_flag(&wait.waiting);
    if (started) {
        const struct timespec delay = {.tv_nsec = 20000000};
        nanosleep(&delay, NULL);
    }
    cudaEvent_t independent = NULL;
    cudaError_t created = cudaEventCreateWithFlags(&independent, cudaEventDisableTiming);
    cudaError_t destroyed = created == cudaSuccess ? cudaEventDestroy(independent) : created;
    bool waiting = !atomic_load_explicit(&wait.done, memory_order_acquire);
    bool timed_out = atomic_load_explicit(&callback->timed_out, memory_order_acquire);
    atomic_store_explicit(&callback->release, true, memory_order_release);
    if (!wait_for_flag(&wait.done)) {
        fputs("Event wait did not finish after releasing the callback\n", stderr);
        return 1;
    }
    if (pthread_join(worker, NULL) != 0)
        return 1;
    CHECK(wait.result, cudaSuccess);
    CHECK(created, cudaSuccess);
    CHECK(destroyed, cudaSuccess);
    if (!started || !waiting || timed_out) {
        fputs("Independent event operations stalled during a callback-backed wait\n",
              stderr);
        return 1;
    }
    puts("PASS CUDA cross-thread event operations during a callback-backed wait");
    return 0;
}

static int check_default_kernel_launch(const char *image)
{
    enum { elements = 17 };
    const unsigned int guard = 0x6d6d6d6du;
    unsigned int left[elements], right[elements], output[elements + 1];
    unsigned int count = elements;
    CUdeviceptr a = 0, b = 0, out = 0;
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUevent finished = NULL;
    DR(cuModuleLoad(&module, image));
    DR(cuModuleGetFunction(&function, module, "vector_add"));
    DR(cuEventCreate(&finished, CU_EVENT_DISABLE_TIMING));
    DR(cuMemAlloc_v2(&a, sizeof(left)));
    DR(cuMemAlloc_v2(&b, sizeof(right)));
    DR(cuMemAlloc_v2(&out, sizeof(output)));
    for (unsigned int index = 0; index < elements; ++index) {
        left[index] = index * 2u + 1u;
        right[index] = index * 3u + 7u;
    }
    DR(cuMemcpyHtoD_v2(a, left, sizeof(left)));
    DR(cuMemcpyHtoD_v2(b, right, sizeof(right)));

    CUstream defaults[] = { NULL, CU_STREAM_LEGACY };
    for (size_t index = 0; index < sizeof(defaults) / sizeof(defaults[0]); ++index) {
        CUstream stream = defaults[index];
        struct callback_data gate = {0};
        DR(cuMemsetD8_v2(out, 0x6d, sizeof(output)));
        DR(cuLaunchHostFunc(stream, block_host_function, &gate));
        if (!wait_for_flag(&gate.started)) {
            atomic_store_explicit(&gate.release, true, memory_order_release);
            (void)cuStreamSynchronize(stream);
            fprintf(stderr, "Default stream host function did not start at case %zu\n", index);
            return 1;
        }
        void *arguments[] = { &a, &b, &out, &count };
        CUresult launched = cuLaunchKernel(function, 1, 1, 1, 64, 1, 1, 0,
                                            stream, arguments, NULL);
        CUresult recorded = launched == CUDA_SUCCESS
            ? cuEventRecord(finished, stream) : launched;
        CUresult queued = recorded == CUDA_SUCCESS ? cuEventQuery(finished) : recorded;
        atomic_store_explicit(&gate.release, true, memory_order_release);
        DR(cuStreamSynchronize(stream));
        CHECK(launched, CUDA_SUCCESS);
        CHECK(recorded, CUDA_SUCCESS);
        CHECK(queued, CUDA_ERROR_NOT_READY);
        if (atomic_load_explicit(&gate.timed_out, memory_order_relaxed)) {
            fprintf(stderr, "Default stream launch waited for the host function at case %zu\n", index);
            return 1;
        }

        DR(cuMemcpyDtoH_v2(output, out, sizeof(output)));
        for (unsigned int item = 0; item < elements; ++item) {
            if (output[item] != left[item] + right[item]) {
                fprintf(stderr, "Default stream kernel result mismatch at %u\n", item);
                return 1;
            }
        }
        if (output[elements] != guard) {
            fputs("Default stream kernel overwrote its output guard\n", stderr);
            return 1;
        }
    }
    DR(cuMemFree_v2(out));
    DR(cuMemFree_v2(b));
    DR(cuMemFree_v2(a));
    DR(cuEventDestroy_v2(finished));
    DR(cuModuleUnload(module));
    puts("PASS CUDA legacy default kernel launches return before a pending host function");
    return 0;
}

int main(int argc, char **argv)
{
    _Static_assert(sizeof(cudaIpcEventHandle_t) == 64, "Runtime IPC event handle size");
    _Static_assert(sizeof(CUipcEventHandle) == 64, "Driver IPC event handle size");
    RT(cudaSetDevice(0));
    cudaStream_t stream = NULL;
    cudaEvent_t event = NULL;
    struct callback_data data = {0};
    unsigned char *after = NULL;
    void *device = NULL;
    RT(cudaMalloc(&device, bytes));
    RT(cudaMallocHost((void **)&data.device_readback, bytes));
    RT(cudaMallocHost((void **)&after, bytes));
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    RT(cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync));
    CHECK(cudaLaunchHostFunc(stream, NULL, NULL), cudaErrorInvalidValue);
    RT(cudaMemsetAsync(device, before_value, bytes, stream));
    RT(cudaMemcpyAsync(data.device_readback, device, bytes, cudaMemcpyDeviceToHost, stream));
    RT(cudaLaunchHostFunc(stream, verify_previous_gpu_work, &data));
    if (!wait_for_flag(&data.started)) {
        fputs("Host function did not start after the preceding GPU readback\n", stderr);
        return 1;
    }
    RT(cudaMemsetAsync(device, after_value, bytes, stream));
    RT(cudaMemcpyAsync(after, device, bytes, cudaMemcpyDeviceToHost, stream));
    RT(cudaEventRecord(event, stream));
    cudaError_t while_blocked = cudaEventQuery(event);
    if (check_event_wait_progress(event, &data) != 0)
        return 1;
    CHECK(while_blocked, cudaErrorNotReady);
    RT(cudaEventSynchronize(event));
    if (!data.readback_correct ||
        atomic_load_explicit(&data.timed_out, memory_order_relaxed) ||
        atomic_load_explicit(&data.calls, memory_order_relaxed) != 1)
        return 1;
    for (size_t i = 0; i < bytes; ++i)
        if (after[i] != after_value)
            return 1;

    void *entry = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    DR(cuGetProcAddress("cuLaunchHostFunc", &entry, 10000,
                       CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    if (!entry || status != CU_GET_PROC_ADDRESS_SUCCESS)
        return 1;
    CUresult (*launch)(CUstream, CUhostFn, void *) = entry;
    DR(launch(NULL, count_callback, &data.calls));
    RT(cudaLaunchHostFunc(stream, count_callback, &data.calls));
    RT(cudaStreamDestroy(stream));
    RT(cudaDeviceSynchronize());
    if (atomic_load_explicit(&data.calls, memory_order_relaxed) != 3)
        return 1;

    int ipc_supported = -1;
    RT(cudaDeviceGetAttribute(&ipc_supported, cudaDevAttrIpcEventSupport, 0));
    if (ipc_supported != 0)
        return 1;
    cudaIpcEventHandle_t ipc_handle, unchanged;
    memset(&ipc_handle, 0xa1, sizeof(ipc_handle));
    unchanged = ipc_handle;
    CHECK(cudaIpcGetEventHandle(&ipc_handle, event), cudaErrorNotSupported);
    if (memcmp(&ipc_handle, &unchanged, sizeof(ipc_handle)) != 0)
        return 1;
    cudaEvent_t imported = event;
    CHECK(cudaIpcOpenEventHandle(&imported, ipc_handle), cudaErrorNotSupported);
    if (imported != event)
        return 1;

    RT(cudaEventDestroy(event));
    RT(cudaFreeHost(data.device_readback));
    RT(cudaFreeHost(after));
    RT(cudaFree(device));
    if (argc > 1 && check_default_kernel_launch(argv[1]) != 0)
        return 1;
    RT(cudaDeviceReset());
    puts("PASS CUDA stream host functions, GPU ordering, and unsupported IPC event ABI");
    return 0;
}
