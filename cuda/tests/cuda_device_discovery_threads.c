#include <cuda.h>
#include <cuda_runtime_api.h>

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { worker_count = 4 };

static atomic_uint queried_workers;
static atomic_bool reset_complete;

struct device_observation {
    struct cudaDeviceProp properties;
    CUuuid uuid;
    int driver_count;
    int runtime_count;
};

static int observe_device(struct device_observation *out)
{
    CUdevice device = -1;
    CUcontext current = NULL;
    char name[256];
    char pci[32];
    int pci_device = -1;
    int sm_count = 0;
    int runtime_sms = 0;
    int major = 0, minor = 0;
    if (cuInit(0) != CUDA_SUCCESS ||
        cuDeviceGetCount(&out->driver_count) != CUDA_SUCCESS ||
        cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuDeviceGetName(name, sizeof(name), device) != CUDA_SUCCESS ||
        cuDeviceGetUuid(&out->uuid, device) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                             device) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                             device) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                             device) != CUDA_SUCCESS ||
        cudaGetDeviceCount(&out->runtime_count) != cudaSuccess ||
        cudaGetDeviceProperties(&out->properties, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&runtime_sms, cudaDevAttrMultiProcessorCount,
                               device) != cudaSuccess ||
        cudaDeviceGetPCIBusId(pci, sizeof(pci), device) != cudaSuccess ||
        cudaDeviceGetByPCIBusId(&pci_device, pci) != cudaSuccess ||
        cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != NULL)
        return 1;
    if (out->driver_count != 1 || out->runtime_count != 1 ||
        out->properties.totalGlobalMem == 0 || out->properties.major != 8 ||
        out->properties.minor != 6 || major != 8 || minor != 6 ||
        pci_device != device || runtime_sms != sm_count ||
        out->properties.multiProcessorCount != sm_count ||
        strcmp(name, out->properties.name) != 0 ||
        memcmp(out->uuid.bytes, out->properties.uuid.bytes, sizeof(out->uuid.bytes)) != 0)
        return 1;
    return 0;
}

static bool same_device(const struct device_observation *a,
                        const struct device_observation *b)
{
    return a->driver_count == b->driver_count &&
           a->runtime_count == b->runtime_count &&
           strcmp(a->properties.name, b->properties.name) == 0 &&
           a->properties.totalGlobalMem == b->properties.totalGlobalMem &&
           a->properties.multiProcessorCount == b->properties.multiProcessorCount &&
           a->properties.pciBusID == b->properties.pciBusID &&
           memcmp(a->uuid.bytes, b->uuid.bytes, sizeof(a->uuid.bytes)) == 0;
}

struct worker_input {
    const struct device_observation *expected;
    bool failed;
};

static void *initialize_on_worker(void *data)
{
    struct device_observation *observation = data;
    return observe_device(observation) == 0 ? NULL : data;
}

static void *observe_across_reset(void *data)
{
    struct worker_input *worker = data;
    struct device_observation observation;
    worker->failed = observe_device(&observation) != 0 ||
                     !same_device(worker->expected, &observation);
    atomic_fetch_add_explicit(&queried_workers, 1, memory_order_release);
    while (!worker->failed &&
           !atomic_load_explicit(&reset_complete, memory_order_acquire)) {
        worker->failed = observe_device(&observation) != 0 ||
                         !same_device(worker->expected, &observation);
        sched_yield();
    }
    if (!worker->failed)
        worker->failed = observe_device(&observation) != 0 ||
                         !same_device(worker->expected, &observation);
    return NULL;
}

static bool check_current_gpu_context(void)
{
    const unsigned char value = 0x6b;
    unsigned char readback = 0;
    void *memory = NULL;
    if (cudaMalloc(&memory, 1) != cudaSuccess)
        return false;
    bool matched = cudaMemset(memory, value, 1) == cudaSuccess &&
                   cudaMemcpy(&readback, memory, 1, cudaMemcpyDeviceToHost) ==
                       cudaSuccess && readback == value;
    return cudaFree(memory) == cudaSuccess && matched;
}

enum { shared_bytes = 257, shared_pattern = 0xa5 };

struct shared_context {
    atomic_uint waiting, published;
    CUcontext bound[2];
    cudaStream_t streams[2];
    cudaEvent_t ready;
    void *device;
};

struct shared_worker {
    struct shared_context *shared;
    unsigned int index;
};

static bool wait_until(const atomic_uint *value, unsigned int expected)
{
    const struct timespec sleep = {.tv_nsec = 1000000};
    for (unsigned int attempt = 0; attempt < 5000; ++attempt) {
        if (atomic_load_explicit(value, memory_order_acquire) == expected)
            return true;
        nanosleep(&sleep, NULL);
    }
    return false;
}

static bool send_bytes(struct shared_context *shared)
{
    if (cudaMalloc(&shared->device, shared_bytes) != cudaSuccess ||
        cudaEventCreateWithFlags(&shared->ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaMemsetAsync(shared->device, shared_pattern, shared_bytes,
                        shared->streams[0]) != cudaSuccess ||
        cudaEventRecord(shared->ready, shared->streams[0]) != cudaSuccess)
        return false;
    atomic_store_explicit(&shared->published, 1, memory_order_release);
    return true;
}

static bool receive_bytes(struct shared_context *shared)
{
    unsigned char *host = NULL;
    cudaStream_t stream = shared->streams[1];
    if (!wait_until(&shared->published, 1) ||
        cudaMallocHost((void **)&host, shared_bytes) != cudaSuccess)
        return false;
    bool matched = cudaStreamWaitEvent(stream, shared->ready, 0) == cudaSuccess &&
                   cudaMemcpyAsync(host, shared->device, shared_bytes,
                                   cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                   cudaStreamSynchronize(stream) == cudaSuccess;
    for (size_t index = 0; matched && index < shared_bytes; ++index)
        matched = host[index] == shared_pattern;
    return cudaFreeHost(host) == cudaSuccess && matched;
}

static void *use_shared_context(void *opaque)
{
    struct shared_worker *worker = opaque;
    struct shared_context *shared = worker->shared;
    unsigned int index = worker->index;
    CUcontext before = NULL;
    atomic_fetch_add_explicit(&shared->waiting, 1, memory_order_release);
    if (!wait_until(&shared->waiting, 2) ||
        cuCtxGetCurrent(&before) != CUDA_SUCCESS || before ||
        cudaSetDevice(0) != cudaSuccess ||
        cuCtxGetCurrent(&shared->bound[index]) != CUDA_SUCCESS ||
        !shared->bound[index] ||
        cudaStreamCreateWithFlags(&shared->streams[index], cudaStreamNonBlocking) != cudaSuccess)
        return opaque;
    bool passed = index == 0 ? send_bytes(shared) : receive_bytes(shared);
    return passed ? NULL : opaque;
}

static bool check_shared_primary(void)
{
    if (cudaDeviceReset() != cudaSuccess)
        return false;
    struct shared_context shared = {0};
    struct shared_worker inputs[] = {{&shared, 0}, {&shared, 1}};
    pthread_t threads[2];
    unsigned int created = 0;
    for (; created < 2; ++created)
        if (pthread_create(&threads[created], NULL, use_shared_context, &inputs[created]))
            break;
    bool passed = created == 2;
    for (unsigned int index = 0; index < created; ++index) {
        void *result = NULL;
        if (pthread_join(threads[index], &result) || result)
            passed = false;
    }
    CUcontext main_context = NULL;
    if (!passed || shared.bound[0] != shared.bound[1] ||
        cudaSetDevice(0) != cudaSuccess ||
        cuCtxGetCurrent(&main_context) != CUDA_SUCCESS ||
        main_context != shared.bound[0])
        return false;
    return cudaEventDestroy(shared.ready) == cudaSuccess &&
           cudaStreamDestroy(shared.streams[0]) == cudaSuccess &&
           cudaStreamDestroy(shared.streams[1]) == cudaSuccess &&
           cudaFree(shared.device) == cudaSuccess;
}

struct context_destruction {
    CUcontext explicit_context;
    CUcontext primary_context;
    atomic_uint phase;
    bool bound;
};

static void *observe_destroyed_context(void *opaque)
{
    struct context_destruction *test = opaque;
    test->bound = cudaSetDevice(0) == cudaSuccess &&
                  cuCtxPushCurrent(test->explicit_context) == CUDA_SUCCESS &&
                  check_current_gpu_context();
    atomic_store_explicit(&test->phase, 1, memory_order_release);
    if (!test->bound || !wait_until(&test->phase, 2))
        return opaque;

    CUcontext current = NULL;
    CUcontext popped = NULL;
    CUdevice device = -1;
    void *memory = NULL;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != test->explicit_context ||
        cuCtxGetDevice(&device) != CUDA_ERROR_CONTEXT_IS_DESTROYED ||
        cudaMalloc(&memory, 1) != cudaErrorContextIsDestroyed ||
        cudaGetLastError() != cudaErrorContextIsDestroyed ||
        cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != test->explicit_context ||
        cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != test->primary_context ||
        !check_current_gpu_context())
        return opaque;
    return NULL;
}

static bool check_explicit_context_destruction(void)
{
    struct context_destruction test = {0};
    if (cuCtxGetCurrent(&test.primary_context) != CUDA_SUCCESS || !test.primary_context ||
        cuCtxCreate(&test.explicit_context, 0, 0) != CUDA_SUCCESS)
        return false;

    pthread_t thread;
    if (pthread_create(&thread, NULL, observe_destroyed_context, &test) != 0) {
        (void)cuCtxDestroy(test.explicit_context);
        return false;
    }
    bool passed = wait_until(&test.phase, 1) && test.bound &&
                  cuCtxDestroy(test.explicit_context) == CUDA_SUCCESS;
    atomic_store_explicit(&test.phase, 2, memory_order_release);
    void *worker_result = NULL;
    if (pthread_join(thread, &worker_result) != 0 || worker_result || !passed)
        return false;

    CUcontext current = NULL;
    return cuCtxGetCurrent(&current) == CUDA_SUCCESS &&
           current == test.primary_context && check_current_gpu_context();
}

int main(void)
{
    pthread_t initializer;
    struct device_observation expected;
    void *worker_result = NULL;
    if (pthread_create(&initializer, NULL, initialize_on_worker, &expected) ||
        pthread_join(initializer, &worker_result) || worker_result) {
        fputs("Worker could not initialize and query the selected GPU\n", stderr);
        return 1;
    }
    if (cudaSetDevice(0) != cudaSuccess || !check_current_gpu_context()) {
        fputs("Main thread could not use CUDA after worker initialization\n", stderr);
        return 1;
    }

    pthread_t workers[worker_count];
    struct worker_input inputs[worker_count];
    unsigned started = 0;
    for (; started < worker_count; ++started) {
        inputs[started] = (struct worker_input){.expected = &expected};
        if (pthread_create(&workers[started], NULL, observe_across_reset,
                           &inputs[started]))
            break;
    }
    while (atomic_load_explicit(&queried_workers, memory_order_acquire) != started)
        sched_yield();

    bool passed = started == worker_count;
    for (int i = 0; passed && i < 3; ++i)
        passed = cudaDeviceReset() == cudaSuccess && check_current_gpu_context();
    atomic_store_explicit(&reset_complete, true, memory_order_release);
    for (unsigned i = 0; i < started; ++i) {
        if (pthread_join(workers[i], NULL) || inputs[i].failed)
            passed = false;
    }
    if (!passed) {
        fputs("Concurrent device discovery changed or reset failed\n", stderr);
        return 1;
    }
    puts("PASS CUDA worker initialization, physical device queries across reset and GPU memory readback");
    if (!check_shared_primary()) {
        fputs("Worker threads could not share the CUDA primary context and ordered GPU copy\n",
              stderr);
        return 1;
    }
    puts("PASS CUDA worker threads share the primary context and verify 257 stream-ordered bytes");
    if (!check_explicit_context_destruction()) {
        fputs("Peer did not retain and recover from an explicitly destroyed CUDA context\n", stderr);
        return 1;
    }
    puts("PASS CUDA peer observes error 709 after explicit context destruction and recovers GPU access");
    return 0;
}
