#include <cuda.h>
#include <cuda_runtime_api.h>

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

static void verify_previous_gpu_work(void *opaque)
{
    struct callback_data *data = opaque;
    data->readback_correct = true;
    for (size_t i = 0; i < bytes; ++i)
        if (data->device_readback[i] != before_value)
            data->readback_correct = false;
    atomic_store_explicit(&data->started, true, memory_order_release);
    if (!wait_for_flag(&data->release))
        atomic_store_explicit(&data->timed_out, true, memory_order_relaxed);
    atomic_fetch_add_explicit(&data->calls, 1, memory_order_relaxed);
}

static void count_callback(void *opaque)
{
    atomic_fetch_add_explicit((atomic_uint *)opaque, 1, memory_order_relaxed);
}

int main(void)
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
    RT(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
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
    atomic_store_explicit(&data.release, true, memory_order_release);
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
    RT(cudaDeviceReset());
    puts("PASS CUDA stream host functions, GPU ordering, and unsupported IPC event ABI");
    return 0;
}
