#define _DARWIN_C_SOURCE 1
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cupti.h>
#include "cupti_activity_bridge.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define REQUIRE(test) do {                                                        \
    if (!(test)) {                                                                 \
        fprintf(stderr, "line %d: %s\n", __LINE__, #test);                           \
        exit(1);                                                                    \
    }                                                                               \
} while (0)

#define CHECK(call, success) do {                                                 \
    int result = (int)(call);                                                      \
    if (result != (int)(success)) {                                                \
        fprintf(stderr, "line %d: %s returned %d\n", __LINE__, #call, result);       \
        exit(1);                                                                    \
    }                                                                               \
} while (0)

#define DRIVER(call) CHECK(call, CUDA_SUCCESS)
#define RUNTIME(call) CHECK(call, cudaSuccess)
#define ACTIVITY(call) CHECK(call, CUPTI_SUCCESS)

enum { VALUE_COUNT = 65, OUTPUT_COUNT = VALUE_COUNT + 2, RECORD_CAPACITY = 8 };

struct KernelActivity {
    CUpti_ActivityKernel9 record;
    bool correct_name;
};

static CUpti_ActivityAPI api_records[RECORD_CAPACITY];
static struct KernelActivity kernel_records[RECORD_CAPACITY];
static size_t api_count;
static size_t kernel_count;

static void CUPTIAPI request_buffer(uint8_t **buffer, size_t *size,
                                    size_t *max_records)
{
    void *memory = NULL;
    *size = 16384;
    *max_records = 0;
    REQUIRE(posix_memalign(&memory, 64, *size) == 0 && memory);
    *buffer = memory;
}

static void CUPTIAPI complete_buffer(CUcontext context, uint32_t stream,
                                     uint8_t *buffer, size_t size, size_t used)
{
    (void)context;
    (void)stream;
    REQUIRE(buffer && used <= size);
    if (used) {
        CUpti_Activity *record = NULL;
        CUptiResult result;
        while ((result = cuptiActivityGetNextRecord(buffer, used, &record)) == CUPTI_SUCCESS) {
            REQUIRE(record);
            if (record->kind == CUPTI_ACTIVITY_KIND_DRIVER ||
                record->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
                REQUIRE(api_count < RECORD_CAPACITY);
                memcpy(&api_records[api_count++], record, sizeof(CUpti_ActivityAPI));
            } else {
                REQUIRE(record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
                REQUIRE(kernel_count < RECORD_CAPACITY);
                struct KernelActivity *kernel = &kernel_records[kernel_count++];
                memcpy(&kernel->record, record, sizeof(kernel->record));
                kernel->correct_name = kernel->record.name &&
                    strcmp(kernel->record.name, "vector_add") == 0;
            }
        }
        REQUIRE(result == CUPTI_ERROR_MAX_LIMIT_REACHED);
    }
    free(buffer);
}

static CUpti_ActivityAPI find_api(CUpti_ActivityKind kind, uint32_t cbid,
                                  uint32_t correlation_id)
{
    size_t matches = 0;
    CUpti_ActivityAPI match = {0};
    for (size_t index = 0; index < api_count; ++index) {
        const CUpti_ActivityAPI *record = &api_records[index];
        if (record->kind == kind && record->cbid == cbid &&
            record->correlationId == correlation_id) {
            match = *record;
            ++matches;
        }
    }
    REQUIRE(matches == 1);
    REQUIRE(match.start != CUPTI_TIMESTAMP_UNKNOWN && match.end >= match.start);
    REQUIRE(match.processId == (uint32_t)getpid() && match.threadId != 0);
    REQUIRE(match.returnValue == 0);
    return match;
}

enum LaunchRoute { RUNTIME_ORDINARY, RUNTIME_PTDS, DRIVER_PTDS };

static void verify_records(enum LaunchRoute route)
{
    REQUIRE(kernel_count == 1 && kernel_records[0].correct_name);
    REQUIRE(api_count == (route == DRIVER_PTDS ? 1u : 2u));
    const CUpti_ActivityKernel9 *kernel = &kernel_records[0].record;
    REQUIRE(kernel->correlationId != 0);
    REQUIRE(kernel->start != CUPTI_TIMESTAMP_UNKNOWN && kernel->end >= kernel->start);
    REQUIRE(kernel->contextId != 0 && kernel->streamId != 0);
    REQUIRE(kernel->gridX == 2 && kernel->gridY == 1 && kernel->gridZ == 1);
    REQUIRE(kernel->blockX == 64 && kernel->blockY == 1 && kernel->blockZ == 1);
    REQUIRE(kernel->queued == CUPTI_TIMESTAMP_UNKNOWN &&
            kernel->submitted == CUPTI_TIMESTAMP_UNKNOWN &&
            kernel->completed == CUPTI_TIMESTAMP_UNKNOWN);
    CUpti_ActivityAPI driver = find_api(
        CUPTI_ACTIVITY_KIND_DRIVER,
        route == DRIVER_PTDS ? NVK_CUPTI_DRIVER_CID_CU_LAUNCH_KERNEL_PTSZ
                             : NVK_CUPTI_DRIVER_CID_CU_LAUNCH_KERNEL,
        kernel->correlationId);
    if (route != DRIVER_PTDS) {
        CUpti_ActivityAPI runtime = find_api(
            CUPTI_ACTIVITY_KIND_RUNTIME,
            route == RUNTIME_PTDS ? NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL_PTSZ
                                  : NVK_CUPTI_RUNTIME_CID_CUDA_LAUNCH_KERNEL,
            kernel->correlationId);
        REQUIRE(driver.threadId == runtime.threadId);
        REQUIRE(runtime.start <= driver.start && driver.end <= runtime.end);
        printf("PASS CUPTI %s Runtime/Driver/Kernel9 join, correlation=%u, %u + %u, context=%u, stream=%u\n",
               route == RUNTIME_PTDS ? "PTDS" : "ordinary", kernel->correlationId,
               runtime.cbid, driver.cbid, kernel->contextId, kernel->streamId);
    } else {
        printf("PASS CUPTI Driver PTDS/Kernel9 join, correlation=%u, cbid=%u, context=%u, stream=%u\n",
               kernel->correlationId, driver.cbid, kernel->contextId, kernel->streamId);
    }
}

int main(int argc, char **argv)
{
    REQUIRE(argc == 2);
    RUNTIME(cudaSetDevice(0));
    RUNTIME(cudaFree(NULL));
    CUcontext context = NULL;
    DRIVER(cuCtxGetCurrent(&context));
    REQUIRE(context);

    cudaLibrary_t library = NULL;
    cudaKernel_t kernel = NULL;
    RUNTIME(cudaLibraryLoadFromFile(&library, argv[1], NULL, NULL, 0, NULL, NULL, 0));
    RUNTIME(cudaLibraryGetKernel(&kernel, library, "vector_add"));
    cudaStream_t stream = NULL;
    RUNTIME(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    uint32_t input_a[VALUE_COUNT], input_b[VALUE_COUNT], output[OUTPUT_COUNT];
    uint32_t *device_a = NULL, *device_b = NULL, *device_output = NULL;
    const uint32_t guard = UINT32_C(0xc5b72582);
    unsigned count_argument = VALUE_COUNT;
    RUNTIME(cudaMalloc((void **)&device_a, sizeof(input_a)));
    RUNTIME(cudaMalloc((void **)&device_b, sizeof(input_b)));
    RUNTIME(cudaMalloc((void **)&device_output, sizeof(output)));
    uint32_t *interior = device_output + 1;
    void *parameters[] = {&device_a, &device_b, &interior, &count_argument};
    const dim3 grid = {2, 1, 1};
    const dim3 block = {64, 1, 1};

    uint32_t activity_version = 0;
    ACTIVITY(cuptiGetVersion(&activity_version));
    REQUIRE(activity_version == 28);
    const char *error_name = NULL;
    ACTIVITY(cuptiGetResultString(CUPTI_ERROR_NOT_COMPATIBLE, &error_name));
    REQUIRE(error_name && strcmp(error_name, "CUPTI_ERROR_NOT_COMPATIBLE") == 0);
    ACTIVITY(cuptiActivityRegisterCallbacks(request_buffer, complete_buffer));
    ACTIVITY(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME));
    ACTIVITY(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DRIVER));
    CHECK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL),
          CUPTI_ERROR_NOT_COMPATIBLE);
    ACTIVITY(cuptiActivityEnableContext(context, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));

    for (enum LaunchRoute route = RUNTIME_ORDINARY; route <= DRIVER_PTDS; ++route) {
        api_count = 0;
        kernel_count = 0;
        for (size_t index = 0; index < VALUE_COUNT; ++index) {
            input_a[index] = (uint32_t)index * 31u + (unsigned)route;
            input_b[index] = 1024u + ((uint32_t)index * 13u);
        }
        for (size_t index = 0; index < OUTPUT_COUNT; ++index)
            output[index] = guard;
        RUNTIME(cudaMemcpy(device_a, input_a, sizeof(input_a), cudaMemcpyHostToDevice));
        RUNTIME(cudaMemcpy(device_b, input_b, sizeof(input_b), cudaMemcpyHostToDevice));
        RUNTIME(cudaMemcpy(device_output, output, sizeof(output), cudaMemcpyHostToDevice));
        if (route == DRIVER_PTDS)
            DRIVER(cuLaunchKernel_ptsz((CUfunction)kernel, grid.x, grid.y, grid.z,
                                      block.x, block.y, block.z, 0, stream, parameters, NULL));
        else if (route == RUNTIME_PTDS)
            RUNTIME(cudaLaunchKernel_ptsz(kernel, grid, block, parameters, 0, stream));
        else
            RUNTIME(cudaLaunchKernel(kernel, grid, block, parameters, 0, stream));
        RUNTIME(cudaStreamSynchronize(stream));
        RUNTIME(cudaMemcpy(output, device_output, sizeof(output), cudaMemcpyDeviceToHost));
        REQUIRE(output[0] == guard && output[OUTPUT_COUNT - 1] == guard);
        for (size_t index = 0; index < VALUE_COUNT; ++index)
            REQUIRE(output[index + 1] == input_a[index] + input_b[index]);
        ACTIVITY(cuptiActivityFlushAll(0));
        verify_records(route);
    }

    size_t dropped = 0;
    ACTIVITY(cuptiActivityGetNumDroppedRecords(NULL, 0, &dropped));
    REQUIRE(dropped == 0);
    ACTIVITY(cuptiActivityDisableContext(context, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    ACTIVITY(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    ACTIVITY(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_DRIVER));
    ACTIVITY(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME));

    RUNTIME(cudaLaunchKernel(kernel, grid, block, parameters, 0, stream));
    RUNTIME(cudaStreamSynchronize(stream));
    ACTIVITY(cuptiActivityFlushAll(0));
    REQUIRE(api_count == 1 && kernel_count == 1);

    RUNTIME(cudaStreamDestroy(stream));
    RUNTIME(cudaLibraryUnload(library));
    RUNTIME(cudaFree(device_output));
    RUNTIME(cudaFree(device_b));
    RUNTIME(cudaFree(device_a));
    puts("PASS verified 65 RTX values and guards per route, zero dropped Activity records, and disabled tracing");
    return 0;
}
