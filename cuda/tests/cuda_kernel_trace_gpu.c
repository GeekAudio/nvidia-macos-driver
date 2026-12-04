#include "backend.h"
#include "cuda_subset.h"
#include "trace_correlation.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { element_count = 257, block_size = 64 };

static int check(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;
    const char *name = NULL;
    cuGetErrorName(result, &name);
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            name ? name : "unknown", result);
    return 0;
}

#define TRY(call) do { if (!check((call), #call)) goto done; } while (0)

static unsigned char *read_cubin(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return NULL;
    }
    unsigned char *bytes = NULL;
    if (fseek(file, 0, SEEK_END) != 0)
        goto done;
    long length = ftell(file);
    if (length <= 0 || (unsigned long)length > SIZE_MAX ||
        fseek(file, 0, SEEK_SET) != 0)
        goto done;
    bytes = malloc((size_t)length);
    if (!bytes || fread(bytes, 1, (size_t)length, file) != (size_t)length) {
        free(bytes);
        bytes = NULL;
        goto done;
    }
    *size = (size_t)length;
done:
    fclose(file);
    return bytes;
}

static uint64_t host_monotonic_ns(void)
{
    struct timespec now;
    assert(clock_gettime(CLOCK_MONOTONIC, &now) == 0);
    assert(now.tv_sec >= 0);
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) +
           (uint64_t)now.tv_nsec;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s vector_add.sm_86.cubin\n", argv[0]);
        return EXIT_FAILURE;
    }

    unsigned char *cubin = NULL;
    size_t cubin_size = 0;
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUdeviceptr device_a = 0, device_b = 0, device_output = 0;
    uint32_t input_a[element_count], input_b[element_count];
    uint32_t output[element_count + 2];
    struct CudaVkKernelTraceRecord record = {0};
    bool record_owned = false;
    uint64_t correlation_token = 0;
    const uint32_t expected_correlation_id = UINT32_C(0x43555054);
    const uint32_t sentinel = UINT32_C(0xbad00bad);
    int status = EXIT_FAILURE;

    cubin = read_cubin(argv[1], &cubin_size);
    if (!cubin)
        goto done;
    TRY(cuInit(0));
    TRY(cuDeviceGet(&device, 0));
    TRY(cuCtxCreate_v2(&context, 0, device));
    if (nvkCudaTraceEnable(context) != CUDA_SUCCESS) {
        fputs("calibrated CLOCK_MONOTONIC/DEVICE trace is unavailable\n",
              stderr);
        goto done;
    }
    TRY(cuModuleLoadData(&module, cubin));
    TRY(cuModuleGetFunction(&function, module, "vector_add"));
    TRY(cuMemAlloc_v2(&device_a, sizeof(input_a)));
    TRY(cuMemAlloc_v2(&device_b, sizeof(input_b)));
    TRY(cuMemAlloc_v2(&device_output, sizeof(output)));

    for (unsigned int index = 0; index < element_count; ++index) {
        input_a[index] = UINT32_C(0x10203040) + index * UINT32_C(31);
        input_b[index] = UINT32_C(0x50607080) ^ (index * UINT32_C(17));
    }
    for (size_t index = 0; index < sizeof(output) / sizeof(output[0]); ++index)
        output[index] = sentinel;
    TRY(cuMemcpyHtoD_v2(device_a, input_a, sizeof(input_a)));
    TRY(cuMemcpyHtoD_v2(device_b, input_b, sizeof(input_b)));
    TRY(cuMemcpyHtoD_v2(device_output, output, sizeof(output)));

    CUdeviceptr output_data = device_output + sizeof(output[0]);
    unsigned int count = element_count;
    void *parameters[] = {&device_a, &device_b, &output_data, &count};
    const unsigned int grid_x =
        (element_count + block_size - 1u) / block_size;
    correlation_token = nvkCudaTraceCorrelationPush(expected_correlation_id);
    if (!correlation_token) {
        fputs("failed to install synthetic public API correlation scope\n",
              stderr);
        goto done;
    }
    TRY(cuLaunchKernel(function, grid_x, 1, 1, block_size, 1, 1, 0,
                       CU_STREAM_LEGACY, parameters, NULL));
    nvkCudaTraceCorrelationPop(correlation_token);
    correlation_token = 0;
    TRY(cuCtxSynchronize());
    TRY(cuMemcpyDtoH_v2(output, device_output, sizeof(output)));
    for (size_t index = 0; index < sizeof(output) / sizeof(output[0]); ++index) {
        uint32_t expected = index > 0 && index <= element_count
                                ? input_a[index - 1] + input_b[index - 1]
                                : sentinel;
        if (output[index] != expected) {
            fprintf(stderr, "vector_add[%zu]: expected 0x%08x, got 0x%08x\n",
                    index, expected, output[index]);
            goto done;
        }
    }

    int available = 0;
    TRY(nvkCudaTracePop(context, &record, &available));
    if (!available) {
        fputs("no completed calibrated kernel trace was emitted\n", stderr);
        goto done;
    }
    record_owned = true;
    unsigned long long expected_stream_id = 0;
    TRY(cuStreamGetId(CU_STREAM_LEGACY, &expected_stream_id));
    uint64_t dropped = UINT64_MAX;
    TRY(nvkCudaTraceDropped(context, &dropped));
    bool valid = record.name && strcmp(record.name, "vector_add") == 0 &&
                 record.api_start_ns != 0 &&
                 record.api_end_ns >= record.api_start_ns &&
                 record.start_ns <= record.end_ns &&
                 record.completed_ns == record.end_ns &&
                 record.context_id == (uint64_t)(uintptr_t)context &&
                 record.stream_id == (uint64_t)expected_stream_id &&
                 record.correlation_id == expected_correlation_id &&
                 record.device_id == 0 &&
                 record.grid[0] == grid_x && record.grid[1] == 1 &&
                 record.grid[2] == 1 && record.block[0] == block_size &&
                 record.block[1] == 1 && record.block[2] == 1 &&
                 record.shared_memory_bytes == 0 && dropped == 0 &&
                 record.end_ns <= host_monotonic_ns();
    if (!valid) {
        fprintf(stderr,
                "trace metadata/time-domain validation failed: name=%s start=%llu end=%llu api=[%llu,%llu] corr=%u context=%llu stream=%llu dropped=%llu\n",
                record.name ? record.name : "(null)",
                (unsigned long long)record.start_ns,
                (unsigned long long)record.end_ns,
                (unsigned long long)record.api_start_ns,
                (unsigned long long)record.api_end_ns,
                record.correlation_id,
                (unsigned long long)record.context_id,
                (unsigned long long)record.stream_id,
                (unsigned long long)dropped);
        nvkCudaTraceRecordRelease(&record);
        record_owned = false;
        goto done;
    }
    printf("PASS one-kernel calibrated trace: %s, CLOCK_MONOTONIC ns, raw ticks [%llu,%llu], error bound %llu ns, corr %u\n",
           record.name,
           (unsigned long long)record.raw_start_ticks,
           (unsigned long long)record.raw_end_ticks,
           (unsigned long long)record.timestamp_error_bound_ns,
           record.correlation_id);
    nvkCudaTraceRecordRelease(&record);
    record_owned = false;

    memset(&record, 0, sizeof(record));
    available = 1;
    TRY(nvkCudaTracePop(context, &record, &available));
    if (available) {
        fputs("trace emitted more than one record for one kernel launch\n",
              stderr);
        nvkCudaTraceRecordRelease(&record);
        goto done;
    }
    TRY(nvkCudaTraceDisable(context));
    status = EXIT_SUCCESS;

done:
    if (correlation_token)
        nvkCudaTraceCorrelationPop(correlation_token);
    if (record_owned)
        nvkCudaTraceRecordRelease(&record);
    if (context)
        (void)nvkCudaTraceDisable(context);
    if (device_output)
        (void)cuMemFree_v2(device_output);
    if (device_b)
        (void)cuMemFree_v2(device_b);
    if (device_a)
        (void)cuMemFree_v2(device_a);
    if (module)
        (void)cuModuleUnload(module);
    if (context)
        (void)cuCtxDestroy_v2(context);
    free(cubin);
    return status;
}
