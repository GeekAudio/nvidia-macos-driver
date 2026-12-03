#include <cuda_runtime.h>

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    wrapper_magic = 0x466243b1u,
    fatbin_magic = 0xba55ed50u,
    target_sm = 86,
    threads_per_block = 64,
    element_count = 259,
    output_capacity = 263,
    sentinel = 0xa5a5a5a5u
};

typedef struct FatbinWrapper {
    uint32_t magic;
    uint32_t version;
    const void *data;
    const void *filename_or_fatbins;
} FatbinWrapper;

typedef struct ThreadStackState {
    atomic_int ready;
    atomic_int release;
    int passed;
} ThreadStackState;

static void host_kernel_stub(void)
{
}

static void write_u16(uint8_t *buffer, size_t *offset, uint16_t value)
{
    buffer[(*offset)++] = (uint8_t)value;
    buffer[(*offset)++] = (uint8_t)(value >> 8);
}

static void write_u32(uint8_t *buffer, size_t *offset, uint32_t value)
{
    for (unsigned shift = 0; shift < 32; shift += 8)
        buffer[(*offset)++] = (uint8_t)(value >> shift);
}

static void write_u64(uint8_t *buffer, size_t *offset, uint64_t value)
{
    for (unsigned shift = 0; shift < 64; shift += 8)
        buffer[(*offset)++] = (uint8_t)(value >> shift);
}

static int check(cudaError_t actual, cudaError_t expected, const char *operation)
{
    if (actual == expected)
        return 1;
    fprintf(stderr, "%s returned %d, expected %d (%s)\n", operation,
            (int)actual, (int)expected, cudaGetErrorString(actual));
    return 0;
}

static int check_config(dim3 grid, dim3 block, size_t shared_memory_bytes,
                        cudaStream_t stream, dim3 expected_grid,
                        dim3 expected_block, size_t expected_shared_memory_bytes,
                        cudaStream_t expected_stream, const char *operation)
{
    if (grid.x != expected_grid.x || grid.y != expected_grid.y ||
        grid.z != expected_grid.z || block.x != expected_block.x ||
        block.y != expected_block.y || block.z != expected_block.z ||
        shared_memory_bytes != expected_shared_memory_bytes ||
        stream != expected_stream) {
        fprintf(stderr, "%s returned a different launch configuration\n", operation);
        return 0;
    }
    return 1;
}

static int pop_config(dim3 *grid, dim3 *block, size_t *shared_memory_bytes,
                      cudaStream_t *stream, const char *operation)
{
    return check(__cudaPopCallConfiguration(grid, block, shared_memory_bytes,
                                            stream),
                 cudaSuccess, operation);
}

static void *thread_stack_probe(void *opaque)
{
    ThreadStackState *state = opaque;
    const dim3 grid = {9, 8, 7};
    const dim3 block = {6, 5, 4};
    const cudaStream_t stream = (cudaStream_t)(uintptr_t)0x12340;
    dim3 popped_grid;
    dim3 popped_block;
    size_t popped_shared = 0;
    cudaStream_t popped_stream = NULL;

    state->passed = __cudaPushCallConfiguration(grid, block, 31, stream) == cudaSuccess;
    atomic_store_explicit(&state->ready, 1, memory_order_release);
    while (!atomic_load_explicit(&state->release, memory_order_acquire))
        sched_yield();
    if (state->passed)
        state->passed = pop_config(&popped_grid, &popped_block, &popped_shared,
                                   &popped_stream, "worker pop") &&
                        check_config(popped_grid, popped_block, popped_shared,
                                     popped_stream, grid, block, 31, stream,
                                     "worker TLS stack");
    return NULL;
}

static int test_configuration_stack(void)
{
    const dim3 outer_grid = {2, 3, 4};
    const dim3 outer_block = {8, 4, 2};
    const cudaStream_t outer_stream = (cudaStream_t)(uintptr_t)0xabc0;
    const dim3 inner_grid = {7, 6, 5};
    const dim3 inner_block = {2, 3, 4};
    const cudaStream_t inner_stream = (cudaStream_t)(uintptr_t)0xdef0;
    dim3 grid;
    dim3 block;
    size_t shared = 0;
    cudaStream_t stream = NULL;

    if (!check(__cudaPopCallConfiguration(&grid, &block, &shared, &stream),
               cudaErrorInvalidConfiguration, "pop empty stack"))
        return 0;
    if (!check((cudaError_t)__cudaPushCallConfiguration(outer_grid, outer_block,
                                                        13, outer_stream),
               cudaSuccess, "push outer"))
        return 0;
    if (!check((cudaError_t)__cudaPushCallConfiguration(inner_grid, inner_block,
                                                        27, inner_stream),
               cudaSuccess, "push inner"))
        return 0;
    if (!check((cudaError_t)__cudaPushCallConfiguration((dim3){0, 1, 1},
                                                        inner_block, 0, NULL),
               cudaErrorInvalidConfiguration, "reject invalid push"))
        return 0;
    if (!pop_config(&grid, &block, &shared, &stream, "pop inner") ||
        !check_config(grid, block, shared, stream, inner_grid, inner_block,
                      27, inner_stream, "inner LIFO"))
        return 0;
    if (!pop_config(&grid, &block, &shared, &stream, "pop outer") ||
        !check_config(grid, block, shared, stream, outer_grid, outer_block,
                      13, outer_stream, "outer LIFO"))
        return 0;

    if (!check((cudaError_t)__cudaPushCallConfiguration(outer_grid, outer_block,
                                                        13, outer_stream),
               cudaSuccess, "push before invalid pop"))
        return 0;
    if (!check(__cudaPopCallConfiguration(&grid, &block, &shared, NULL),
               cudaErrorInvalidValue, "reject invalid pop outputs"))
        return 0;
    if (!pop_config(&grid, &block, &shared, &stream, "pop after invalid pop") ||
        !check_config(grid, block, shared, stream, outer_grid, outer_block,
                      13, outer_stream, "pop state preserved"))
        return 0;

    ThreadStackState state = {0};
    pthread_t worker;
    if (pthread_create(&worker, NULL, thread_stack_probe, &state) != 0) {
        fprintf(stderr, "pthread_create failed\n");
        return 0;
    }
    while (!atomic_load_explicit(&state.ready, memory_order_acquire))
        sched_yield();
    if (!check((cudaError_t)__cudaPushCallConfiguration(outer_grid, outer_block,
                                                        13, outer_stream),
               cudaSuccess, "push main-thread config")) {
        atomic_store_explicit(&state.release, 1, memory_order_release);
        pthread_join(worker, NULL);
        return 0;
    }
    atomic_store_explicit(&state.release, 1, memory_order_release);
    if (pthread_join(worker, NULL) != 0 || !state.passed) {
        fprintf(stderr, "worker thread did not retain an independent TLS stack\n");
        return 0;
    }
    if (!pop_config(&grid, &block, &shared, &stream, "pop main-thread config") ||
        !check_config(grid, block, shared, stream, outer_grid, outer_block,
                      13, outer_stream, "main-thread TLS stack"))
        return 0;
    if (!check(cudaGetLastError(), cudaErrorInvalidValue,
               "consume sticky invalid-pop error"))
        return 0;

    puts("PASS modern launch configuration stack (nested, error recovery, TLS)");
    return 1;
}

static int read_file(const char *path, uint8_t **bytes, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        return 0;
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return 0;
    }
    long length = ftell(file);
    if (length <= 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return 0;
    }
    *bytes = malloc((size_t)length);
    if (!*bytes) {
        fclose(file);
        return 0;
    }
    *size = (size_t)length;
    int ok = fread(*bytes, 1, *size, file) == *size;
    fclose(file);
    return ok;
}

static int launch_vector_add(const char *cubin_path)
{
    uint8_t *cubin = NULL;
    size_t cubin_size = 0;
    uint8_t *fatbin = NULL;
    void **registration = NULL;
    void *device_a = NULL;
    void *device_b = NULL;
    void *device_output = NULL;
    cudaStream_t stream = NULL;
    cudaEvent_t start = NULL;
    cudaEvent_t stop = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    int passed = 0;

    if (!read_file(cubin_path, &cubin, &cubin_size)) {
        fprintf(stderr, "cannot read cubin: %s\n", cubin_path);
        goto cleanup;
    }

    const size_t object_header_size = 64;
    const size_t object_size = object_header_size + cubin_size;
    const size_t fatbin_size = 16 + object_size;
    fatbin = calloc(1, fatbin_size);
    if (!fatbin)
        goto cleanup;
    size_t offset = 0;
    write_u32(fatbin, &offset, fatbin_magic);
    write_u16(fatbin, &offset, 1);
    write_u16(fatbin, &offset, 16);
    write_u64(fatbin, &offset, object_size);
    write_u16(fatbin, &offset, 2);
    write_u16(fatbin, &offset, 0);
    write_u32(fatbin, &offset, (uint32_t)object_header_size);
    write_u64(fatbin, &offset, cubin_size);
    write_u32(fatbin, &offset, 0);
    write_u32(fatbin, &offset, 0);
    write_u32(fatbin, &offset, 0);
    write_u32(fatbin, &offset, target_sm);
    offset = 16 + object_header_size;
    memcpy(fatbin + offset, cubin, cubin_size);

    FatbinWrapper wrapper = {wrapper_magic, 1, fatbin, NULL};
    registration = __cudaRegisterFatBinary(&wrapper);
    if (!registration) {
        fprintf(stderr, "fatbin registration failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        goto cleanup;
    }
    __cudaRegisterFunction(registration,
                           (const char *)(uintptr_t)&host_kernel_stub,
                           (char *)"vector_add", "vector_add", -1,
                           NULL, NULL, NULL, NULL, NULL);
    if (!check(cudaGetLastError(), cudaSuccess, "register vector_add"))
        goto cleanup;

    uint32_t host_a[output_capacity];
    uint32_t host_b[output_capacity];
    uint32_t host_output[output_capacity];
    for (size_t index = 0; index < output_capacity; ++index) {
        host_a[index] = 0xffff0001u + (uint32_t)index * 2654435761u;
        host_b[index] = ((uint32_t)index ^ 0x87654321u) * 17u;
        host_output[index] = sentinel;
    }

    if (!check(cudaMalloc(&device_a, sizeof(host_a)), cudaSuccess, "cudaMalloc(a)") ||
        !check(cudaMalloc(&device_b, sizeof(host_b)), cudaSuccess, "cudaMalloc(b)") ||
        !check(cudaMalloc(&device_output, sizeof(host_output)), cudaSuccess,
               "cudaMalloc(output)"))
        goto cleanup;
    if (!check(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice),
               cudaSuccess, "copy a") ||
        !check(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice),
               cudaSuccess, "copy b") ||
        !check(cudaMemcpy(device_output, host_output, sizeof(host_output),
                          cudaMemcpyHostToDevice), cudaSuccess, "initialize output"))
        goto cleanup;

    if (!check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess,
               "create stream") ||
        !check(cudaEventCreate(&start), cudaSuccess, "create start event") ||
        !check(cudaEventCreate(&stop), cudaSuccess, "create stop event"))
        goto cleanup;

    unsigned int count = element_count;
    void *arguments[] = {&device_a, &device_b, &device_output, &count};
    cudaLaunchAttribute ignore = {0};
    ignore.id = cudaLaunchAttributeIgnore;
    cudaLaunchConfig_t config = {
        .gridDim = {(element_count + threads_per_block - 1) / threads_per_block, 1, 1},
        .blockDim = {threads_per_block, 1, 1},
        .dynamicSmemBytes = 0,
        .stream = stream,
        .attrs = &ignore,
        .numAttrs = 1
    };

    if (!check(cudaEventRecord(start, stream), cudaSuccess, "record start event") ||
        !check(cudaLaunchKernelExC(&config, (const void *)&host_kernel_stub, arguments),
               cudaSuccess, "Ex launch with ignore attribute") ||
        !check(cudaEventRecord(stop, stream), cudaSuccess, "record stop event") ||
        !check(cudaEventSynchronize(stop), cudaSuccess, "synchronize stop event"))
        goto cleanup;

    float elapsed_ms = -1.0f;
    if (!check(cudaEventElapsedTime(&elapsed_ms, start, stop), cudaSuccess,
               "measure launch with GPU events"))
        goto cleanup;
    if (!isfinite(elapsed_ms) || elapsed_ms <= 0.0f) {
        fprintf(stderr, "invalid launch interval: %f ms\n", elapsed_ms);
        goto cleanup;
    }

    if (!check(cudaMemcpy(host_output, device_output, sizeof(host_output),
                          cudaMemcpyDeviceToHost), cudaSuccess, "copy output"))
        goto cleanup;
    for (size_t index = 0; index < output_capacity; ++index) {
        uint32_t expected = sentinel;
        if (index < element_count)
            expected = host_a[index] + host_b[index];
        if (host_output[index] != expected) {
            fprintf(stderr, "index %zu expected %08x, got %08x\n", index,
                    expected, host_output[index]);
            goto cleanup;
        }
    }

    config.attrs = NULL;
    config.numAttrs = 0;
    if (!check(cudaLaunchKernelExC(&config, (const void *)&host_kernel_stub, arguments),
               cudaSuccess, "Ex launch without attributes") ||
        !check(cudaDeviceSynchronize(), cudaSuccess, "synchronize second launch"))
        goto cleanup;

    cudaLaunchAttribute unsupported = {0};
    unsupported.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    config.attrs = &unsupported;
    config.numAttrs = 1;
    if (!check(cudaLaunchKernelExC(&config, (const void *)&host_kernel_stub, arguments),
               cudaErrorNotSupported, "reject Hopper PDL attribute on Ampere"))
        goto cleanup;

    cudaLaunchAttribute invalid = {0};
    invalid.id = (cudaLaunchAttributeID)99;
    config.attrs = &invalid;
    if (!check(cudaLaunchKernelExC(&config, (const void *)&host_kernel_stub, arguments),
               cudaErrorInvalidValue, "reject unknown launch attribute"))
        goto cleanup;

    config.attrs = NULL;
    if (!check(cudaLaunchKernelExC(&config, (const void *)&host_kernel_stub, arguments),
               cudaErrorInvalidValue, "reject missing attribute storage"))
        goto cleanup;

    cudaLaunchConfig_t invalid_config = config;
    invalid_config.numAttrs = 0;
    invalid_config.gridDim.x = 0;
    if (!check(cudaLaunchKernelExC(&invalid_config, (const void *)&host_kernel_stub,
                                  arguments),
               cudaErrorInvalidConfiguration, "reject zero grid dimension"))
        goto cleanup;

    printf("PASS cudaLaunchKernelExC: %d elements, guards intact, GPU event interval %.6f ms\n",
           element_count, elapsed_ms);

    /* NULL in a PTDS launch must address the capturing per-thread stream. */
    config.stream = NULL;
    config.numAttrs = 0;
    void *second_arguments[] = {&device_output, &device_b, &device_output, &count};
    if (!check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal),
               cudaSuccess, "start per-thread capture"))
        goto cleanup;
    const void *function = (const void *)&host_kernel_stub;
    cudaError_t first = cudaLaunchKernel_ptsz(function, config.gridDim, config.blockDim,
                                               arguments, config.dynamicSmemBytes, NULL);
    cudaError_t second = cudaLaunchKernelExC_ptsz(&config, function, second_arguments);
    cudaError_t ended = cudaStreamEndCapture(cudaStreamPerThread, &graph);
    if (!check(first, cudaSuccess, "capture a PTDS launch") ||
        !check(second, cudaSuccess, "capture a PTDS extended launch") ||
        !check(ended, cudaSuccess, "end per-thread capture"))
        goto cleanup;
    size_t nodes = 0;
    if (!check(cudaGraphGetNodes(graph, NULL, &nodes), cudaSuccess, "read PTDS graph nodes") ||
        nodes != 2 ||
        !check(cudaGraphInstantiateWithFlags(&exec, graph, 0), cudaSuccess, "instantiate PTDS graph") ||
        !check(cudaGraphLaunch_ptsz(exec, NULL), cudaSuccess, "launch on implicit PTDS") ||
        !check(cudaMemcpy_ptds(host_output, device_output, sizeof(host_output),
                               cudaMemcpyDeviceToHost), cudaSuccess, "download PTDS launch results"))
        goto cleanup;
    for (size_t index = 0; index < output_capacity; ++index) {
        const uint32_t expected = index < element_count
            ? host_a[index] + host_b[index] + host_b[index] : sentinel;
        if (host_output[index] != expected) {
            fprintf(stderr, "PTDS launch index %zu expected %08x, got %08x\n",
                    index, expected, host_output[index]);
            goto cleanup;
        }
    }
    unsigned int flags;
    int priority;
    if (!check(cudaStreamGetFlags_ptsz(NULL, &flags), cudaSuccess, "PTDS stream flags") ||
        !check(cudaStreamGetPriority_ptsz(NULL, &priority), cudaSuccess, "PTDS stream priority") ||
        flags != cudaStreamDefault || priority != 0 ||
        !check(cudaLaunchCooperativeKernel_ptsz(function, config.gridDim, config.blockDim,
                                                arguments, 0, NULL),
               cudaErrorNotSupported, "PTDS unsupported cooperative launch"))
        goto cleanup;
    printf("PASS CUDA Runtime PTDS kernel and extended launch, %d elements and guards\n",
           element_count);

    if (!check((cudaError_t)__cudaPushCallConfiguration(config.gridDim, config.blockDim,
                                                         0, stream),
               cudaSuccess, "save configuration before reset") ||
        !check(cudaDeviceReset(), cudaSuccess, "reset with a registered kernel"))
        goto cleanup;
    exec = NULL;
    graph = NULL;
    start = stop = NULL;
    stream = NULL;
    device_a = device_b = device_output = NULL;

    dim3 reset_grid, reset_block;
    size_t reset_shared;
    cudaStream_t reset_stream;
    if (!check(cudaPeekAtLastError(), cudaSuccess, "clear Runtime error on reset") ||
        !check(__cudaPopCallConfiguration(&reset_grid, &reset_block, &reset_shared, &reset_stream),
               cudaErrorInvalidConfiguration, "discard configuration on reset"))
        goto cleanup;
    (void)cudaGetLastError();
    for (size_t index = 0; index < output_capacity; ++index)
        host_output[index] = sentinel;
    if (!check(cudaMalloc(&device_a, sizeof(host_a)), cudaSuccess, "allocate new a") ||
        !check(cudaMalloc(&device_b, sizeof(host_b)), cudaSuccess, "allocate new b") ||
        !check(cudaMalloc(&device_output, sizeof(host_output)), cudaSuccess, "allocate new output") ||
        !check(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice),
               cudaSuccess, "copy new a") ||
        !check(cudaMemcpy(device_b, host_b, sizeof(host_b), cudaMemcpyHostToDevice),
               cudaSuccess, "copy new b") ||
        !check(cudaMemcpy(device_output, host_output, sizeof(host_output), cudaMemcpyHostToDevice),
               cudaSuccess, "initialize new output") ||
        !check(cudaLaunchKernelExC(&config, function, arguments), cudaSuccess,
               "launch the same registered kernel after reset") ||
        !check(cudaMemcpy(host_output, device_output, sizeof(host_output), cudaMemcpyDeviceToHost),
               cudaSuccess, "download result after reset"))
        goto cleanup;
    for (size_t index = 0; index < output_capacity; ++index) {
        const uint32_t expected = index < element_count ? host_a[index] + host_b[index] : sentinel;
        if (host_output[index] != expected) {
            fprintf(stderr, "post-reset index %zu expected %08x, got %08x\n",
                    index, expected, host_output[index]);
            goto cleanup;
        }
    }
    printf("PASS CUDA Runtime registered kernel reloaded after reset, %d elements and guards\n",
           element_count);
    passed = 1;

cleanup:
    if (exec)
        check(cudaGraphExecDestroy(exec), cudaSuccess, "destroy executable graph");
    if (graph)
        check(cudaGraphDestroy(graph), cudaSuccess, "destroy graph");
    if (stop)
        check(cudaEventDestroy(stop), cudaSuccess, "destroy stop event");
    if (start)
        check(cudaEventDestroy(start), cudaSuccess, "destroy start event");
    if (stream)
        check(cudaStreamDestroy(stream), cudaSuccess, "destroy stream");
    if (device_output)
        check(cudaFree(device_output), cudaSuccess, "free output");
    if (device_b)
        check(cudaFree(device_b), cudaSuccess, "free b");
    if (device_a)
        check(cudaFree(device_a), cudaSuccess, "free a");
    if (registration)
        __cudaUnregisterFatBinary(registration);
    free(fatbin);
    free(cubin);
    return passed;
}

int main(int argc, char **argv)
{
    if (!test_configuration_stack())
        return EXIT_FAILURE;
    if (argc == 2 && strcmp(argv[1], "--stack-only") == 0)
        return EXIT_SUCCESS;
    if (argc != 2) {
        fprintf(stderr, "usage: %s [--stack-only | vector_add.sm_86.cubin]\n", argv[0]);
        return EXIT_FAILURE;
    }
    return launch_vector_add(argv[1]) ? EXIT_SUCCESS : EXIT_FAILURE;
}
