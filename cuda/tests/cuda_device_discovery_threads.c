#include <cuda.h>
#include <cuda_runtime_api.h>

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

enum { worker_count = 4 };

static atomic_uint queried_workers;
static atomic_bool reset_complete;

struct device_observation {
    cudaDeviceProp properties;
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
    return 0;
}
