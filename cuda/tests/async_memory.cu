#include <cuda_runtime.h>
#include <cuda.h>

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>

/* Explicit PTDS entry points are exercised even when this test is built with
 * the legacy default-stream compile mode. */
extern "C" cudaError_t CUDARTAPI cudaMemcpy_ptds(
    void *dst, const void *src, size_t count, cudaMemcpyKind kind);
extern "C" cudaError_t CUDARTAPI cudaMemset_ptds(
    void *pointer, int value, size_t count);

extern "C" __global__ void vector_add(const unsigned int *left,
                                      const unsigned int *right,
                                      unsigned int *output,
                                      unsigned int count)
{
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = left[index] + right[index];
}

namespace {

constexpr unsigned int word_guard = 0xa5b6c7d8u;
constexpr unsigned char byte_guard = 0xd3u;
constexpr unsigned int block_size = 64;
constexpr unsigned int count = 257;

bool check(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess)
        return true;
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(error), static_cast<int>(error));
    return false;
}

bool expect(cudaError_t actual, cudaError_t expected, const char *operation)
{
    if (actual == expected)
        return true;
    std::fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n",
                 operation, cudaGetErrorString(actual), static_cast<int>(actual),
                 cudaGetErrorString(expected), static_cast<int>(expected));
    return false;
}

bool expect_driver(CUresult actual, CUresult expected, const char *operation)
{
    if (actual == expected)
        return true;
    const char *actual_name = nullptr;
    const char *expected_name = nullptr;
    (void)cuGetErrorName(actual, &actual_name);
    (void)cuGetErrorName(expected, &expected_name);
    std::fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n",
                 operation, actual_name ? actual_name : "unknown", actual,
                 expected_name ? expected_name : "unknown", expected);
    return false;
}

#define TRY(call)                                                              \
    do {                                                                       \
        if (!check((call), #call))                                              \
            goto cleanup;                                                      \
    } while (false)

bool test_memory_info()
{
    using MemGetInfoV2 = CUresult (*)(size_t *, size_t *);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    size_t driver_free_bytes = 0;
    size_t driver_total_bytes = 0;
    size_t after_allocation_free = 0;
    size_t after_allocation_total = 0;
    void *allocation = nullptr;
    void *entrypoint = nullptr;
    void *versioned_entrypoint = nullptr;
    MemGetInfoV2 resolved_mem_get_info = nullptr;
    enum cudaDriverEntryPointQueryResult query_result =
        cudaDriverEntryPointSymbolNotFound;
    struct cudaDeviceProp properties{};
    bool passed = false;

    if (!expect_driver(cuInit(0), CUDA_SUCCESS, "cuInit before memory-info query"))
        goto cleanup;
    if (!expect_driver(cuMemGetInfo_v2(&free_bytes, &total_bytes),
                       CUDA_ERROR_INVALID_CONTEXT,
                       "Driver memory info without a current context"))
        goto cleanup;
    if (!check(cudaGetDriverEntryPointByVersion(
                   "cuMemGetInfo", &entrypoint, 3020,
                   cudaEnableDefault, &query_result),
               "resolve CUDA 3.2 cuMemGetInfo"))
        goto cleanup;
    if (query_result != cudaDriverEntryPointSuccess || !entrypoint) {
        std::fprintf(stderr, "cuMemGetInfo v2 ABI was not resolved at CUDA 3.2\n");
        goto cleanup;
    }
    resolved_mem_get_info = reinterpret_cast<MemGetInfoV2>(entrypoint);

    query_result = cudaDriverEntryPointSymbolNotFound;
    if (!check(cudaGetDriverEntryPointByVersion(
                   "cuMemGetInfo", &versioned_entrypoint, 2000,
                   cudaEnableDefault, &query_result),
               "reject legacy 32-bit cuMemGetInfo ABI"))
        goto cleanup;
    if (query_result != cudaDriverEntryPointVersionNotSufficent ||
        versioned_entrypoint) {
        std::fprintf(stderr, "legacy cuMemGetInfo ABI was not rejected safely\n");
        goto cleanup;
    }

    query_result = cudaDriverEntryPointSymbolNotFound;
    if (!check(cudaGetDriverEntryPointByVersion(
                   "cuMemGetInfo_v2", &versioned_entrypoint, 3020,
                   cudaEnableDefault, &query_result),
               "resolve explicit cuMemGetInfo_v2"))
        goto cleanup;
    if (query_result != cudaDriverEntryPointSuccess ||
        versioned_entrypoint != entrypoint) {
        std::fprintf(stderr, "explicit cuMemGetInfo_v2 did not match base resolver\n");
        goto cleanup;
    }
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo"))
        goto cleanup;
    if (total_bytes == 0 || free_bytes > total_bytes) {
        std::fprintf(stderr, "invalid CUDA memory info: free=%zu total=%zu\n",
                     free_bytes, total_bytes);
        goto cleanup;
    }

    if (!check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties"))
        goto cleanup;
    if (properties.totalGlobalMem != total_bytes) {
        std::fprintf(stderr,
                     "memory-info total %zu differs from totalGlobalMem %zu\n",
                     total_bytes, properties.totalGlobalMem);
        goto cleanup;
    }

    if (!expect_driver(resolved_mem_get_info(&driver_free_bytes,
                                             &driver_total_bytes),
                       CUDA_SUCCESS, "resolved cuMemGetInfo_v2"))
        goto cleanup;
    if (driver_total_bytes != total_bytes || driver_free_bytes > driver_total_bytes) {
        std::fprintf(stderr,
                     "invalid Driver memory info: free=%zu total=%zu, Runtime total=%zu\n",
                     driver_free_bytes, driver_total_bytes, total_bytes);
        goto cleanup;
    }

    if (!check(cudaMalloc(&allocation, 1024u * 1024u), "memory-info test allocation"))
        goto cleanup;
    if (!check(cudaMemGetInfo(&after_allocation_free, &after_allocation_total),
               "cudaMemGetInfo after allocation"))
        goto cleanup;
    if (after_allocation_total != total_bytes ||
        after_allocation_free > after_allocation_total) {
        std::fprintf(stderr,
                     "invalid post-allocation memory info: free=%zu total=%zu\n",
                     after_allocation_free, after_allocation_total);
        goto cleanup;
    }
    passed = true;

cleanup:
    if (allocation && !check(cudaFree(allocation), "free memory-info test allocation"))
        passed = false;
    if (passed) {
        std::printf("PASS CUDA memory info: free=%zu total=%zu, post-allocation free=%zu\n",
                    free_bytes, total_bytes, after_allocation_free);
    }
    return passed;
}

bool test_culink_entrypoint_resolution()
{
    struct LinkSymbol {
        const char *name;
        void *address;
        unsigned int introduced_version;
    };
    const LinkSymbol symbols[] = {
        {"cuLinkCreate", reinterpret_cast<void *>(cuLinkCreate_v2), 6050},
        {"cuLinkCreate_v2", reinterpret_cast<void *>(cuLinkCreate_v2), 6050},
        {"cuLinkAddData", reinterpret_cast<void *>(cuLinkAddData_v2), 6050},
        {"cuLinkAddData_v2", reinterpret_cast<void *>(cuLinkAddData_v2), 6050},
        {"cuLinkAddFile", reinterpret_cast<void *>(cuLinkAddFile_v2), 6050},
        {"cuLinkAddFile_v2", reinterpret_cast<void *>(cuLinkAddFile_v2), 6050},
        {"cuLinkComplete", reinterpret_cast<void *>(cuLinkComplete), 5050},
        {"cuLinkDestroy", reinterpret_cast<void *>(cuLinkDestroy), 5050},
    };

    for (const LinkSymbol &symbol : symbols) {
        void *resolved = reinterpret_cast<void *>(static_cast<uintptr_t>(1));
        enum cudaDriverEntryPointQueryResult status =
            cudaDriverEntryPointSuccess;
        const unsigned int before_introduction =
            symbol.introduced_version - 10;

        if (!check(cudaGetDriverEntryPointByVersion(
                       symbol.name, &resolved, before_introduction,
                       cudaEnableDefault, &status),
                   "query cuLink entrypoint before its supported ABI"))
            return false;
        if (status != cudaDriverEntryPointVersionNotSufficent || resolved) {
            std::fprintf(stderr,
                         "%s was exposed before CUDA API %u\n",
                         symbol.name, symbol.introduced_version);
            return false;
        }

        if (!check(cudaGetDriverEntryPointByVersion(
                       symbol.name, &resolved, symbol.introduced_version,
                       cudaEnableDefault, &status),
                   "query cuLink entrypoint at its supported ABI"))
            return false;
        if (status != cudaDriverEntryPointSuccess ||
            resolved != symbol.address) {
            std::fprintf(stderr,
                         "%s did not resolve to its exact implementation at CUDA API %u\n",
                         symbol.name, symbol.introduced_version);
            return false;
        }
    }

    std::puts("PASS cuLink resolver names and CUDA API version gates");
    return true;
}

bool test_copy_kernel_chain()
{
    constexpr size_t storage_words = count + 2;
    constexpr size_t storage_bytes = storage_words * sizeof(unsigned int);
    unsigned int host_left[storage_words];
    unsigned int host_right[storage_words];
    unsigned int host_result[storage_words];
    unsigned int result[storage_words] = {};
    unsigned int *pinned_left = nullptr;
    unsigned int *pinned_right = nullptr;
    unsigned int *pinned_result = nullptr;
    unsigned int *device_left = nullptr;
    unsigned int *device_right = nullptr;
    unsigned int *device_temporary = nullptr;
    unsigned int *device_output = nullptr;
    cudaStream_t upload = nullptr;
    cudaStream_t compute = nullptr;
    cudaStream_t copy = nullptr;
    cudaEvent_t uploaded = nullptr;
    cudaEvent_t computed = nullptr;
    cudaEvent_t copied = nullptr;
    bool passed = false;

    for (size_t index = 0; index < storage_words; ++index) {
        host_left[index] = word_guard;
        host_right[index] = word_guard;
        host_result[index] = word_guard;
    }
    for (unsigned int index = 0; index < count; ++index) {
        host_left[index + 1] = 0xffff0001u + index * 2654435761u;
        host_right[index + 1] = (index ^ 0x87654321u) * 17u;
    }

    do {
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_left),
                          storage_bytes, cudaHostAllocPortable));
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_right),
                          storage_bytes, cudaHostAllocDefault));
        TRY(cudaMallocHost(&pinned_result, storage_bytes));
        std::memcpy(pinned_left, host_left, storage_bytes);
        std::memcpy(pinned_right, host_right, storage_bytes);
        std::memcpy(pinned_result, host_result, storage_bytes);

        TRY(cudaMalloc(&device_left, storage_bytes));
        TRY(cudaMalloc(&device_right, storage_bytes));
        TRY(cudaMalloc(&device_temporary, storage_bytes));
        TRY(cudaMalloc(&device_output, storage_bytes));
        TRY(cudaMemcpy(device_left, host_left, storage_bytes,
                       cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(device_right, host_right, storage_bytes,
                       cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(device_temporary, host_result, storage_bytes,
                       cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(device_output, host_result, storage_bytes,
                       cudaMemcpyHostToDevice));

        TRY(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
        TRY(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        TRY(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        TRY(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
        TRY(cudaEventCreateWithFlags(&computed, cudaEventDisableTiming));
        TRY(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));

        TRY(cudaMemcpyAsync(device_left + 1, pinned_left + 1,
                            count * sizeof(unsigned int),
                            cudaMemcpyHostToDevice, upload));
        TRY(cudaMemcpyAsync(device_right + 1, pinned_right + 1,
                            count * sizeof(unsigned int),
                            cudaMemcpyHostToDevice, upload));
        TRY(cudaEventRecord(uploaded, upload));
        TRY(cudaStreamWaitEvent(compute, uploaded, 0));

        vector_add<<<dim3((count + block_size - 1) / block_size),
                     dim3(block_size), 0, compute>>>(
            device_left + 1, device_right + 1, device_temporary + 1, count);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(computed, compute));
        TRY(cudaStreamWaitEvent(copy, computed, 0));

        TRY(cudaMemcpyAsync(device_output + 1, device_temporary + 1,
                            count * sizeof(unsigned int),
                            cudaMemcpyDeviceToDevice, copy));
        TRY(cudaEventRecord(copied, copy));
        TRY(cudaMemcpyAsync(pinned_result + 1, device_output + 1,
                            count * sizeof(unsigned int),
                            cudaMemcpyDeviceToHost, copy));
        TRY(cudaEventSynchronize(copied));
        TRY(cudaStreamSynchronize(copy));

        if (std::memcmp(pinned_left, host_left, storage_bytes) != 0 ||
            std::memcmp(pinned_right, host_right, storage_bytes) != 0) {
            std::fprintf(stderr, "pinned H2D source or its guards changed\n");
            goto cleanup;
        }
        TRY(cudaMemcpy(result, device_left, storage_bytes,
                       cudaMemcpyDeviceToHost));
        if (std::memcmp(result, host_left, storage_bytes) != 0) {
            std::fprintf(stderr, "H2D destination data or guards differ\n");
            goto cleanup;
        }
        TRY(cudaMemcpy(result, device_right, storage_bytes,
                       cudaMemcpyDeviceToHost));
        if (std::memcmp(result, host_right, storage_bytes) != 0) {
            std::fprintf(stderr, "second H2D destination data or guards differ\n");
            goto cleanup;
        }
        for (unsigned int index = 0; index < count; ++index)
            host_result[index + 1] =
                host_left[index + 1] + host_right[index + 1];
        TRY(cudaMemcpy(result, device_temporary, storage_bytes,
                       cudaMemcpyDeviceToHost));
        if (std::memcmp(result, host_result, storage_bytes) != 0) {
            std::fprintf(stderr, "kernel output data or guards differ\n");
            goto cleanup;
        }
        TRY(cudaMemcpy(result, device_output, storage_bytes,
                       cudaMemcpyDeviceToHost));
        if (std::memcmp(result, host_result, storage_bytes) != 0) {
            std::fprintf(stderr, "D2D destination data or guards differ\n");
            goto cleanup;
        }
        std::memcpy(result, pinned_result, storage_bytes);

        if (result[0] != word_guard || result[count + 1] != word_guard) {
            std::fprintf(stderr, "asynchronous pipeline overwrote a word guard\n");
            goto cleanup;
        }
        for (unsigned int index = 0; index < count; ++index) {
            const unsigned int expected =
                host_left[index + 1] + host_right[index + 1];
            if (result[index + 1] != expected) {
                std::fprintf(stderr,
                             "pipeline result at %u: expected %08x, got %08x\n",
                             index, expected, result[index + 1]);
                goto cleanup;
            }
        }

        passed = true;
    } while (false);

    if (passed)
        std::printf("PASS pinned H2D -> vector_add -> D2D -> pinned D2H, "
                    "%u results and guards\n", count);

cleanup:
    if (upload) (void)cudaStreamSynchronize(upload);
    if (compute) (void)cudaStreamSynchronize(compute);
    if (copy) (void)cudaStreamSynchronize(copy);
    if (copied) (void)cudaEventDestroy(copied);
    if (computed) (void)cudaEventDestroy(computed);
    if (uploaded) (void)cudaEventDestroy(uploaded);
    if (copy) (void)cudaStreamDestroy(copy);
    if (compute) (void)cudaStreamDestroy(compute);
    if (upload) (void)cudaStreamDestroy(upload);
    if (device_output) (void)cudaFree(device_output);
    if (device_temporary) (void)cudaFree(device_temporary);
    if (device_right) (void)cudaFree(device_right);
    if (device_left) (void)cudaFree(device_left);
    if (pinned_result) (void)cudaFreeHost(pinned_result);
    if (pinned_right) (void)cudaFreeHost(pinned_right);
    if (pinned_left) (void)cudaFreeHost(pinned_left);
    return passed;
}

bool test_graph_raw_kernel_chain_event_boundary()
{
    constexpr unsigned int visible_kernel_count = 9;
    constexpr unsigned int tail_kernel_count = 3;
    constexpr unsigned int total_kernel_count =
        visible_kernel_count + tail_kernel_count;
    constexpr size_t storage_words = count + 2;
    constexpr size_t storage_bytes = storage_words * sizeof(unsigned int);
    unsigned int host_initial[storage_words];
    unsigned int host_delta[storage_words];
    unsigned int actual[storage_words] = {};
    unsigned int *device_accumulator = nullptr;
    unsigned int *device_delta = nullptr;
    unsigned int *pinned_mid = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t mid_event = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool capture_active = false;
    bool passed = false;

    for (size_t index = 0; index < storage_words; ++index) {
        host_initial[index] = word_guard;
        host_delta[index] = word_guard;
    }
    for (unsigned int index = 0; index < count; ++index) {
        host_initial[index + 1] = 100u + index;
        host_delta[index + 1] = 1u + (index % 7u);
    }

    do {
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_mid), storage_bytes,
                          cudaHostAllocDefault));
        std::memset(pinned_mid, 0, storage_bytes);
        pinned_mid[0] = word_guard;
        pinned_mid[count + 1] = word_guard;
        TRY(cudaMalloc(reinterpret_cast<void **>(&device_accumulator), storage_bytes));
        TRY(cudaMalloc(reinterpret_cast<void **>(&device_delta), storage_bytes));
        TRY(cudaMemcpy(device_accumulator, host_initial, storage_bytes,
                       cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(device_delta, host_delta, storage_bytes,
                       cudaMemcpyHostToDevice));
        TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        TRY(cudaEventCreateWithFlags(&mid_event, cudaEventDisableTiming));

        TRY(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        capture_active = true;
        for (unsigned int index = 0; index < visible_kernel_count; ++index) {
            vector_add<<<dim3((count + block_size - 1) / block_size),
                         dim3(block_size), 0, stream>>>(
                device_accumulator + 1, device_delta + 1,
                device_accumulator + 1, count);
            TRY(cudaGetLastError());
        }

        /* The pinned D2H and event expose the first RAW-dependent segment
         * before the graph's extra tail kernels execute. */
        TRY(cudaMemcpyAsync(pinned_mid + 1, device_accumulator + 1,
                            count * sizeof(unsigned int),
                            cudaMemcpyDeviceToHost, stream));
        TRY(cudaEventRecordWithFlags(mid_event, stream,
                                     cudaEventRecordExternal));
        for (unsigned int index = 0; index < tail_kernel_count; ++index) {
            vector_add<<<dim3((count + block_size - 1) / block_size),
                         dim3(block_size), 0, stream>>>(
                device_accumulator + 1, device_delta + 1,
                device_accumulator + 1, count);
            TRY(cudaGetLastError());
        }
        TRY(cudaStreamEndCapture(stream, &graph));
        capture_active = false;
        if (!graph) {
            std::fprintf(stderr, "graph capture returned no graph\n");
            goto cleanup;
        }
        TRY(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        TRY(cudaGraphLaunch(exec, stream));

        /* Check host visibility at the event boundary before synchronizing
         * the later tail kernels or reading the final accumulator. */
        TRY(cudaEventSynchronize(mid_event));
        if (pinned_mid[0] != word_guard ||
            pinned_mid[count + 1] != word_guard) {
            std::fprintf(stderr, "graph event D2H changed a pinned guard\n");
            goto cleanup;
        }
        for (unsigned int index = 0; index < count; ++index) {
            const unsigned int expected = host_initial[index + 1] +
                visible_kernel_count * host_delta[index + 1];
            if (pinned_mid[index + 1] != expected) {
                std::fprintf(stderr,
                             "graph event result at %u: expected %08x, got %08x\n",
                             index, expected, pinned_mid[index + 1]);
                goto cleanup;
            }
        }

        TRY(cudaStreamSynchronize(stream));
        TRY(cudaMemcpy(actual, device_accumulator, storage_bytes,
                       cudaMemcpyDeviceToHost));
        if (actual[0] != word_guard || actual[count + 1] != word_guard) {
            std::fprintf(stderr, "graph tail kernels changed a device guard\n");
            goto cleanup;
        }
        for (unsigned int index = 0; index < count; ++index) {
            const unsigned int expected = host_initial[index + 1] +
                total_kernel_count * host_delta[index + 1];
            if (actual[index + 1] != expected) {
                std::fprintf(stderr,
                             "graph tail result at %u: expected %08x, got %08x\n",
                             index, expected, actual[index + 1]);
                goto cleanup;
            }
        }
        passed = true;
    } while (false);

    if (passed)
        std::printf("PASS CUDA graph RAW chain: %u dependent kernels, "
                    "pinned event boundary after %u and %u tail kernels\n",
                    total_kernel_count, visible_kernel_count,
                    tail_kernel_count);

cleanup:
    if (capture_active && stream) {
        cudaGraph_t incomplete_graph = nullptr;
        (void)cudaStreamEndCapture(stream, &incomplete_graph);
        if (incomplete_graph)
            (void)cudaGraphDestroy(incomplete_graph);
    }
    if (stream) (void)cudaStreamSynchronize(stream);
    if (exec) (void)cudaGraphExecDestroy(exec);
    if (graph) (void)cudaGraphDestroy(graph);
    if (mid_event) (void)cudaEventDestroy(mid_event);
    if (stream) (void)cudaStreamDestroy(stream);
    if (device_delta) (void)cudaFree(device_delta);
    if (device_accumulator) (void)cudaFree(device_accumulator);
    if (pinned_mid) (void)cudaFreeHost(pinned_mid);
    return passed;
}

bool test_unaligned_byte_copies_and_fills()
{
    constexpr size_t buffer_size = 127;
    constexpr size_t host_size = 137;
    constexpr unsigned int fill_count = 7;
    const size_t offsets[fill_count] = {1, 3, 9, 19, 41, 73, 126};
    const size_t lengths[fill_count] = {1, 2, 3, 7, 31, 37, 1};
    unsigned char expected[buffer_size];
    unsigned char host_source[host_size];
    unsigned char host_destination[host_size];
    unsigned char *pinned_source = nullptr;
    unsigned char *pinned_destination = nullptr;
    unsigned char *device_bytes = nullptr;
    unsigned char *device_copy = nullptr;
    cudaStream_t work = nullptr;
    cudaStream_t readback = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t filled = nullptr;
    bool passed = false;

    std::memset(expected, byte_guard, sizeof(expected));
    std::memset(host_source, byte_guard, sizeof(host_source));
    std::memset(host_destination, byte_guard, sizeof(host_destination));
    for (size_t index = 0; index < sizeof(host_source); ++index)
        host_source[index] = static_cast<unsigned char>((index * 37u + 11u) & 0xffu);

    do {
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_source),
                          sizeof(host_source), cudaHostAllocDefault));
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_destination),
                          sizeof(host_destination), cudaHostAllocDefault));
        std::memcpy(pinned_source, host_source, sizeof(host_source));
        std::memcpy(pinned_destination, host_destination,
                    sizeof(host_destination));

        TRY(cudaMalloc(&device_bytes, buffer_size));
        TRY(cudaMalloc(&device_copy, buffer_size));
        TRY(cudaMemset(device_bytes, byte_guard, buffer_size));
        TRY(cudaMemset(device_copy, byte_guard, buffer_size));
        TRY(cudaStreamCreateWithFlags(&work, cudaStreamNonBlocking));
        TRY(cudaStreamCreateWithFlags(&readback, cudaStreamNonBlocking));
        TRY(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        TRY(cudaEventCreateWithFlags(&filled, cudaEventDisableTiming));

        for (unsigned int index = 0; index < fill_count; ++index) {
            const unsigned char value =
                static_cast<unsigned char>(0x20u + index * 9u);
            TRY(cudaMemsetAsync(device_bytes + offsets[index], value,
                                lengths[index], work));
            std::memset(expected + offsets[index], value, lengths[index]);
        }
        TRY(cudaMemcpyAsync(device_bytes + 3, pinned_source + 5, 17,
                            cudaMemcpyHostToDevice, work));
        std::memcpy(expected + 3, host_source + 5, 17);
        TRY(cudaMemcpyAsync(device_copy + 7, device_bytes + 3, 17,
                            cudaMemcpyDeviceToDevice, work));
        unsigned char copied_expected[17];
        std::memcpy(copied_expected, expected + 3, sizeof(copied_expected));
        TRY(cudaEventRecord(ready, work));
        TRY(cudaStreamWaitEvent(readback, ready, 0));
        TRY(cudaMemcpyAsync(pinned_destination + 9, device_copy + 7, 17,
                            cudaMemcpyDeviceToHost, readback));
        TRY(cudaEventRecord(filled, work));
        TRY(cudaEventSynchronize(filled));
        TRY(cudaStreamSynchronize(readback));

        unsigned char actual[buffer_size];
        unsigned char copied_actual[buffer_size];
        TRY(cudaMemcpy(actual, device_bytes, sizeof(actual),
                       cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(copied_actual, device_copy, sizeof(copied_actual),
                       cudaMemcpyDeviceToHost));
        std::memcpy(host_destination, pinned_destination,
                    sizeof(host_destination));
        for (size_t index = 0; index < sizeof(actual); ++index) {
            if (actual[index] != expected[index]) {
                std::fprintf(stderr,
                             "unaligned fill/copy byte %zu: expected %02x, got %02x\n",
                             index, expected[index], actual[index]);
                goto cleanup;
            }
        }
        if (std::memcmp(host_destination + 9, copied_expected,
                        sizeof(copied_expected)) != 0) {
            std::fprintf(stderr, "unaligned D2H copy result or host guards differ\n");
            goto cleanup;
        }
        for (size_t index = 0; index < sizeof(host_destination); ++index) {
            if ((index < 9 || index >= 26) &&
                host_destination[index] != byte_guard) {
                std::fprintf(stderr,
                             "unaligned D2H overwrote host guard byte %zu\n",
                             index);
                goto cleanup;
            }
        }
        for (size_t index = 0; index < sizeof(copied_actual); ++index) {
            const unsigned char expected_copy =
                index >= 7 && index < 24 ? copied_expected[index - 7]
                                         : byte_guard;
            if (copied_actual[index] != expected_copy) {
                std::fprintf(stderr,
                             "unaligned D2D guard byte %zu: expected %02x, got %02x\n",
                             index, expected_copy, copied_actual[index]);
                goto cleanup;
            }
        }

        /* Async copies must reject device ranges that cross the allocation
         * boundary, a device pointer used as a host endpoint, and overlap. */
        if (!expect(cudaMemcpyAsync(device_bytes + buffer_size - 1,
                                   pinned_source, 2, cudaMemcpyHostToDevice,
                                   work),
                    cudaErrorInvalidValue, "out-of-range H2D")) {
            goto cleanup;
        }
        if (!expect(cudaMemcpyAsync(device_copy, device_bytes, 8,
                                   cudaMemcpyHostToDevice, work),
                    cudaErrorInvalidValue, "device pointer passed as H2D source")) {
            goto cleanup;
        }
        if (!expect(cudaMemcpyAsync(device_bytes, pinned_source, 8,
                                   cudaMemcpyDeviceToHost, work),
                    cudaErrorInvalidValue, "device pointer passed as D2H destination")) {
            goto cleanup;
        }
        if (!expect(cudaMemcpyAsync(device_bytes + 1, device_bytes, 12,
                                   cudaMemcpyDeviceToDevice, work),
                    cudaErrorInvalidValue, "overlapping D2D")) {
            goto cleanup;
        }
        if (!expect(cudaMemcpyAsync(nullptr, nullptr, 0, cudaMemcpyDefault,
                                   work),
                    cudaSuccess, "zero-byte copy")) {
            goto cleanup;
        }
        if (!expect(cudaMemsetAsync(nullptr, 0, 0, work),
                    cudaSuccess, "zero-byte memset")) {
            goto cleanup;
        }
        if (!expect(cudaMemcpyAsync(nullptr, pinned_source, 1,
                                   cudaMemcpyHostToDevice, work),
                    cudaErrorInvalidValue, "null positive-length copy")) {
            goto cleanup;
        }
        if (!expect(cudaMemsetAsync(nullptr, 0, 1, work),
                    cudaErrorInvalidValue, "null positive-length memset")) {
            goto cleanup;
        }
        if (!expect(cudaGetLastError(), cudaErrorInvalidValue,
                    "invalid async call last-error status")) {
            goto cleanup;
        }

        passed = true;
    } while (false);

    if (passed)
        std::printf("PASS unaligned async D8 fills and byte copies, "
                    "range/direction/overlap checks, guards\n");

cleanup:
    if (work) (void)cudaStreamSynchronize(work);
    if (readback) (void)cudaStreamSynchronize(readback);
    if (filled) (void)cudaEventDestroy(filled);
    if (ready) (void)cudaEventDestroy(ready);
    if (readback) (void)cudaStreamDestroy(readback);
    if (work) (void)cudaStreamDestroy(work);
    if (device_copy) (void)cudaFree(device_copy);
    if (device_bytes) (void)cudaFree(device_bytes);
    if (pinned_destination) (void)cudaFreeHost(pinned_destination);
    if (pinned_source) (void)cudaFreeHost(pinned_source);
    return passed;
}

bool test_default_stream_and_pageable_staging()
{
    constexpr size_t copy_size = 73;
    unsigned char source[copy_size];
    unsigned char destination[copy_size] = {};
    unsigned char *pinned = nullptr;
    unsigned char *device = nullptr;
    cudaStream_t nonblocking = nullptr;
    cudaEvent_t uploaded = nullptr;
    cudaEvent_t downloaded = nullptr;
    bool passed = false;

    for (size_t index = 0; index < copy_size; ++index)
        source[index] = static_cast<unsigned char>((index * 19u + 3u) & 0xffu);

    do {
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned), copy_size,
                          cudaHostAllocDefault));
        std::memcpy(pinned, source, copy_size);
        TRY(cudaMalloc(&device, copy_size));
        TRY(cudaStreamCreateWithFlags(&nonblocking, cudaStreamNonBlocking));
        TRY(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
        TRY(cudaEventCreateWithFlags(&downloaded, cudaEventDisableTiming));

        TRY(cudaMemcpyAsync(device, pinned, copy_size, cudaMemcpyHostToDevice,
                            nonblocking));
        TRY(cudaEventRecord(uploaded, nonblocking));
        TRY(cudaStreamWaitEvent(nullptr, uploaded, 0));
        TRY(cudaMemcpyAsync(destination, device, copy_size,
                            cudaMemcpyDefault, nullptr));
        TRY(cudaEventRecord(downloaded, nullptr));
        TRY(cudaEventSynchronize(downloaded));
        if (std::memcmp(destination, source, copy_size) != 0) {
            std::fprintf(stderr, "default-stream event dependency copy differs\n");
            goto cleanup;
        }

        /* Pageable buffers use staging owned by the driver until the stream
         * completes. The host preserves these arrays through synchronization. */
        std::memset(destination, 0, sizeof(destination));
        TRY(cudaMemcpyAsync(device, source, copy_size, cudaMemcpyDefault,
                            nonblocking));
        TRY(cudaEventRecord(uploaded, nonblocking));
        TRY(cudaEventSynchronize(uploaded));
        TRY(cudaMemcpyAsync(destination, device, copy_size,
                            cudaMemcpyDefault, nonblocking));
        TRY(cudaEventRecord(uploaded, nonblocking));
        TRY(cudaEventSynchronize(uploaded));
        if (std::memcmp(destination, source, copy_size) != 0) {
            std::fprintf(stderr, "pageable staged copies differ\n");
            goto cleanup;
        }

        passed = true;
    } while (false);

    if (passed)
        std::printf("PASS explicit default-stream wait and pageable async copies\n");

cleanup:
    if (nonblocking) (void)cudaStreamSynchronize(nonblocking);
    if (downloaded) (void)cudaEventDestroy(downloaded);
    if (uploaded) (void)cudaEventDestroy(uploaded);
    if (nonblocking) (void)cudaStreamDestroy(nonblocking);
    if (device) (void)cudaFree(device);
    if (pinned) (void)cudaFreeHost(pinned);
    return passed;
}

bool test_large_pageable_upload()
{
    // Cross two staging boundaries and finish with an unaligned tail.
    constexpr size_t payload = 129u * 1024u * 1024u + 31u;
    constexpr size_t guard = 13;
    constexpr size_t bytes = payload + 2 * guard;
    auto *source = static_cast<unsigned char *>(std::malloc(payload));
    auto *readback = static_cast<unsigned char *>(std::malloc(bytes));
    unsigned char *device = nullptr;
    cudaStream_t stream = nullptr;
    bool passed = false;

    if (!source || !readback) {
        std::fprintf(stderr, "large pageable copy test could not allocate its host buffers\n");
        goto cleanup;
    }
    for (size_t i = 0; i < payload; ++i)
        source[i] = static_cast<unsigned char>(i * 19u ^ (i >> 14) ^ (i >> 23));

    TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    TRY(cudaMalloc(&device, bytes));
    TRY(cudaMemsetAsync(device, byte_guard, bytes, stream));
    TRY(cudaMemcpyAsync(device + guard, source, payload, cudaMemcpyHostToDevice, stream));
    TRY(cudaStreamSynchronize(stream));
    TRY(cudaMemcpy(readback, device, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(readback + guard, source, payload) != 0) {
        std::fprintf(stderr, "large pageable copy data differs\n");
        goto cleanup;
    }
    for (size_t i = 0; i < guard; ++i) {
        if (readback[i] != byte_guard || readback[guard + payload + i] != byte_guard) {
            std::fprintf(stderr, "large pageable copy changed a guard\n");
            goto cleanup;
        }
    }
    std::printf("PASS large pageable async upload across staging boundaries\n");
    passed = true;

cleanup:
    if (stream) (void)cudaStreamSynchronize(stream);
    if (stream) (void)cudaStreamDestroy(stream);
    if (device) (void)cudaFree(device);
    std::free(readback);
    std::free(source);
    return passed;
}

bool test_ptds_copy_and_fill()
{
    constexpr size_t payload = 73;
    constexpr size_t storage = payload + 2;
    constexpr unsigned char guard = 0xd3u;
    constexpr unsigned char fill_value = 0x6bu;
    unsigned char source[storage];
    unsigned char pageable_source[storage];
    unsigned char pageable_h2h[storage];
    unsigned char actual[storage];
    unsigned char *pinned_source = nullptr;
    unsigned char *pinned_destination = nullptr;
    unsigned char *device_source = nullptr;
    unsigned char *device_fill = nullptr;
    unsigned char *device_copy = nullptr;
    cudaStream_t unrelated_capture = nullptr;
    cudaGraph_t ptds_graph = nullptr;
    cudaGraphExec_t ptds_exec = nullptr;
    cudaGraph_t rejected_graph = nullptr;
    cudaGraph_t unrelated_graph = nullptr;
    cudaGraphNode_t nodes[4] = {};
    size_t node_count = 0;
    enum cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    bool ptds_capture_active = false;
    bool unrelated_capture_active = false;
    bool passed = false;

    std::memset(source, guard, sizeof(source));
    std::memset(pageable_source, guard, sizeof(pageable_source));
    std::memset(pageable_h2h, guard, sizeof(pageable_h2h));
    std::memset(actual, guard, sizeof(actual));
    for (size_t index = 0; index < payload; ++index) {
        const unsigned char value =
            static_cast<unsigned char>((index * 37u + 11u) & 0xffu);
        source[index + 1] = value;
        pageable_source[index + 1] =
            static_cast<unsigned char>((index * 19u + 7u) & 0xffu);
    }

    do {
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_source), storage,
                          cudaHostAllocDefault));
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_destination), storage,
                          cudaHostAllocDefault));
        std::memcpy(pinned_source, source, storage);
        std::memset(pinned_destination, guard, storage);
        TRY(cudaMalloc(reinterpret_cast<void **>(&device_source), storage));
        TRY(cudaMalloc(reinterpret_cast<void **>(&device_fill), storage));
        TRY(cudaMalloc(reinterpret_cast<void **>(&device_copy), storage));
        TRY(cudaMemset(device_source, guard, storage));
        TRY(cudaMemset(device_fill, guard, storage));
        TRY(cudaMemset(device_copy, guard, storage));
        TRY(cudaStreamCreate(&unrelated_capture));

        /* Host-dependent copies reject capture on the selected PTDS stream,
         * and an unsupported call invalidates only that capture attempt. */
        struct CaptureRejectCase {
            void *dst;
            const void *src;
            cudaMemcpyKind kind;
            const char *name;
        };
        const CaptureRejectCase rejected_copies[] = {
            {device_source + 1, pinned_source + 1, cudaMemcpyHostToDevice,
             "PTDS pinned H2D during capture"},
            {device_source + 1, pageable_source + 1, cudaMemcpyHostToDevice,
             "PTDS pageable H2D during capture"},
            {pinned_destination + 1, device_source + 1, cudaMemcpyDeviceToHost,
             "PTDS D2H during capture"},
        };
        for (const CaptureRejectCase &item : rejected_copies) {
            if (!check(cudaStreamBeginCapture(cudaStreamPerThread,
                                              cudaStreamCaptureModeThreadLocal),
                       "begin PTDS host-copy rejection capture"))
                goto cleanup;
            ptds_capture_active = true;
            if (!expect(cudaMemcpy_ptds(item.dst, item.src, payload, item.kind),
                        cudaErrorStreamCaptureUnsupported, item.name))
                goto cleanup;
            const cudaError_t end_status =
                cudaStreamEndCapture(cudaStreamPerThread, &rejected_graph);
            ptds_capture_active = false;
            if (!expect(end_status, cudaErrorStreamCaptureInvalidated,
                        "end rejected PTDS host-copy capture") || rejected_graph) {
                if (rejected_graph) {
                    (void)cudaGraphDestroy(rejected_graph);
                    rejected_graph = nullptr;
                }
                std::fprintf(stderr,
                             "rejected PTDS host transfer produced a capture graph\n");
                goto cleanup;
            }
        }

        /* Pinned H2D and D2H complete on return; the host-visible D2H bytes
         * are checked before any later synchronization can hide a short wait. */
        TRY(cudaMemcpy_ptds(device_source + 1, pinned_source + 1, payload,
                            cudaMemcpyHostToDevice));
        TRY(cudaMemcpy_ptds(pinned_destination + 1, device_source + 1, payload,
                            cudaMemcpyDeviceToHost));
        if (pinned_destination[0] != guard ||
            pinned_destination[storage - 1] != guard ||
            std::memcmp(pinned_destination + 1, source + 1, payload) != 0) {
            std::fprintf(stderr,
                         "PTDS pinned H2D/D2H visibility or host guards differ\n");
            goto cleanup;
        }

        /* Pageable H2D stages the bytes on the host, then finishes on the
         * per-thread stream. Synchronize that stream before checking device data. */
        TRY(cudaMemcpy_ptds(device_source + 1, pageable_source + 1, payload,
                            cudaMemcpyHostToDevice));
        TRY(cudaStreamSynchronize(cudaStreamPerThread));
        std::memset(pinned_destination, guard, storage);
        TRY(cudaMemcpy_ptds(pinned_destination + 1, device_source + 1, payload,
                            cudaMemcpyDeviceToHost));
        if (std::memcmp(pinned_destination, pageable_source, storage) != 0) {
            std::fprintf(stderr,
                         "PTDS pageable H2D result or pinned D2H guards differ\n");
            goto cleanup;
        }

        /* H2H must fence earlier work in the selected stream before copying
         * a pinned D2H result into pageable host memory. */
        TRY(cudaMemcpyAsync(pinned_destination + 1, device_source + 1, payload,
                            cudaMemcpyDeviceToHost, cudaStreamPerThread));
        TRY(cudaMemcpy_ptds(pageable_h2h + 1, pinned_destination + 1, payload,
                            cudaMemcpyHostToHost));
        if (pageable_h2h[0] != guard ||
            pageable_h2h[storage - 1] != guard ||
            std::memcmp(pageable_h2h + 1, pageable_source + 1, payload) != 0) {
            std::fprintf(stderr,
                         "PTDS H2H did not expose the preceding D2H result\n");
            goto cleanup;
        }

        /* Capture on PTDS: both synchronous API variants must target the
         * per-thread stream and remain enqueue-only while capture is active. */
        TRY(cudaMemset(device_fill, guard, storage));
        TRY(cudaMemset(device_copy, guard, storage));
        TRY(cudaStreamBeginCapture(cudaStreamPerThread,
                                   cudaStreamCaptureModeThreadLocal));
        ptds_capture_active = true;
        if (!expect(cudaStreamIsCapturing(cudaStreamLegacy, &capture_status),
                    cudaErrorStreamCaptureImplicit,
                    "legacy stream status during PTDS capture"))
            goto cleanup;
        TRY(cudaMemset_ptds(device_fill + 1, fill_value, payload));
        TRY(cudaMemcpy_ptds(device_copy + 1, device_source + 1, payload,
                            cudaMemcpyDeviceToDevice));
        TRY(cudaStreamEndCapture(cudaStreamPerThread, &ptds_graph));
        ptds_capture_active = false;

        node_count = 0;
        TRY(cudaGraphGetNodes(ptds_graph, nullptr, &node_count));
        if (node_count != 2) {
            std::fprintf(stderr,
                         "PTDS capture recorded %zu nodes, expected memset + D2D\n",
                         node_count);
            goto cleanup;
        }
        TRY(cudaGraphGetNodes(ptds_graph, nodes, &node_count));
        size_t memset_nodes = 0;
        size_t copy_nodes = 0;
        for (size_t index = 0; index < node_count; ++index) {
            enum cudaGraphNodeType type;
            TRY(cudaGraphNodeGetType(nodes[index], &type));
            memset_nodes += type == cudaGraphNodeTypeMemset;
            copy_nodes += type == cudaGraphNodeTypeMemcpy;
        }
        if (memset_nodes != 1 || copy_nodes != 1) {
            std::fprintf(stderr,
                         "PTDS graph node types: memset=%zu memcpy=%zu\n",
                         memset_nodes, copy_nodes);
            goto cleanup;
        }
        TRY(cudaGraphInstantiate(&ptds_exec, ptds_graph, 0));
        TRY(cudaGraphLaunch(ptds_exec, cudaStreamPerThread));
        TRY(cudaStreamSynchronize(cudaStreamPerThread));

        TRY(cudaMemcpy(actual, device_fill, storage, cudaMemcpyDeviceToHost));
        for (size_t index = 0; index < storage; ++index) {
            const unsigned char expected =
                index > 0 && index + 1 < storage ? fill_value : guard;
            if (actual[index] != expected) {
                std::fprintf(stderr,
                             "captured PTDS memset byte %zu: expected %02x, got %02x\n",
                             index, expected, actual[index]);
                goto cleanup;
            }
        }
        std::memcpy(actual, pageable_source, storage);
        TRY(cudaMemcpy(pageable_source, device_copy, storage,
                       cudaMemcpyDeviceToHost));
        for (size_t index = 0; index < storage; ++index) {
            const unsigned char expected =
                index > 0 && index + 1 < storage ? actual[index] : guard;
            if (pageable_source[index] != expected) {
                std::fprintf(stderr,
                             "captured PTDS D2D byte %zu: expected %02x, got %02x\n",
                             index, expected, pageable_source[index]);
                goto cleanup;
            }
        }

        /* While an unrelated blocking stream is captured, PTDS operations and
         * a host transfer must stay outside its graph. The sentinel async fill
         * is the graph's sole node. */
        TRY(cudaStreamBeginCapture(unrelated_capture,
                                   cudaStreamCaptureModeThreadLocal));
        unrelated_capture_active = true;
        TRY(cudaMemsetAsync(device_fill + 1, 0x22, payload,
                            unrelated_capture));
        TRY(cudaMemset_ptds(device_fill + 1, fill_value, payload));
        TRY(cudaMemcpy_ptds(device_copy + 1, device_source + 1, payload,
                            cudaMemcpyDeviceToDevice));
        TRY(cudaMemcpy_ptds(pinned_destination + 1, device_copy + 1, payload,
                            cudaMemcpyDeviceToHost));
        TRY(cudaStreamEndCapture(unrelated_capture, &unrelated_graph));
        unrelated_capture_active = false;
        node_count = 0;
        TRY(cudaGraphGetNodes(unrelated_graph, nullptr, &node_count));
        if (node_count != 1) {
            std::fprintf(stderr,
                         "PTDS calls changed unrelated stream capture: %zu nodes, expected 1\n",
                         node_count);
            goto cleanup;
        }
        TRY(cudaGraphGetNodes(unrelated_graph, nodes, &node_count));
        {
            enum cudaGraphNodeType type;
            TRY(cudaGraphNodeGetType(nodes[0], &type));
            if (type != cudaGraphNodeTypeMemset) {
                std::fprintf(stderr,
                             "unrelated capture sentinel changed graph node type\n");
                goto cleanup;
            }
        }
        if (std::memcmp(pinned_destination + 1, pageable_source + 1,
                        payload) != 0) {
            std::fprintf(stderr,
                         "PTDS D2H was not host-visible during unrelated capture\n");
            goto cleanup;
        }
        TRY(cudaMemcpy(actual, device_fill, storage, cudaMemcpyDeviceToHost));
        for (size_t index = 0; index < storage; ++index) {
            const unsigned char expected =
                index > 0 && index + 1 < storage ? fill_value : guard;
            if (actual[index] != expected) {
                std::fprintf(stderr,
                             "PTDS fill escaped its stream during unrelated capture at %zu\n",
                             index);
                goto cleanup;
            }
        }

        if (!expect(cudaMemcpy_ptds(device_copy + storage - 1,
                                   pinned_source, 2,
                                   cudaMemcpyHostToDevice),
                    cudaErrorInvalidDevicePointer, "PTDS H2D range overrun") ||
            !expect(cudaMemcpy_ptds(device_copy + 1,
                                   device_source + storage - 1, 2,
                                   cudaMemcpyDeviceToDevice),
                    cudaErrorInvalidDevicePointer, "PTDS D2D range overrun") ||
            !expect(cudaMemset_ptds(device_fill + storage - 1, fill_value, 2),
                    cudaErrorInvalidDevicePointer, "PTDS memset range overrun") ||
            !expect(cudaGetLastError(), cudaErrorInvalidDevicePointer,
                    "PTDS invalid-call last-error status"))
            goto cleanup;
        if (!expect(cudaMemcpy_ptds(nullptr, nullptr, 0, cudaMemcpyDefault),
                    cudaSuccess, "zero-byte PTDS copy") ||
            !expect(cudaMemset_ptds(nullptr, 0, 0), cudaSuccess,
                    "zero-byte PTDS memset") ||
            !expect(cudaMemcpy_ptds(nullptr, pinned_source, 1,
                                   cudaMemcpyHostToDevice),
                    cudaErrorInvalidValue, "null positive-length PTDS copy") ||
            !expect(cudaMemset_ptds(nullptr, 0, 1), cudaErrorInvalidValue,
                    "null positive-length PTDS memset") ||
            !expect(cudaGetLastError(), cudaErrorInvalidValue,
                    "PTDS null-call last-error status"))
            goto cleanup;

        passed = true;
    } while (false);

    if (passed)
        std::puts("PASS PTDS sync copies/fill: capture routing, legacy isolation, host visibility, guards, and range failures");

cleanup:
    if (ptds_capture_active) {
        cudaGraph_t abandoned = nullptr;
        (void)cudaStreamEndCapture(cudaStreamPerThread, &abandoned);
        if (abandoned)
            (void)cudaGraphDestroy(abandoned);
    }
    if (unrelated_capture_active) {
        cudaGraph_t abandoned = nullptr;
        (void)cudaStreamEndCapture(unrelated_capture, &abandoned);
        if (abandoned)
            (void)cudaGraphDestroy(abandoned);
    }
    if (unrelated_graph) (void)cudaGraphDestroy(unrelated_graph);
    if (ptds_exec) (void)cudaGraphExecDestroy(ptds_exec);
    if (ptds_graph) (void)cudaGraphDestroy(ptds_graph);
    if (unrelated_capture) (void)cudaStreamDestroy(unrelated_capture);
    if (device_copy) (void)cudaFree(device_copy);
    if (device_fill) (void)cudaFree(device_fill);
    if (device_source) (void)cudaFree(device_source);
    if (pinned_destination) (void)cudaFreeHost(pinned_destination);
    if (pinned_source) (void)cudaFreeHost(pinned_source);
    return passed;
}

bool test_pending_pinned_free()
{
    constexpr size_t copy_size = 4u * 1024u * 1024u;
    unsigned char *expected =
        static_cast<unsigned char *>(std::malloc(copy_size));
    unsigned char *actual =
        static_cast<unsigned char *>(std::malloc(copy_size));
    unsigned char *pinned = nullptr;
    unsigned char *device = nullptr;
    unsigned char *pending_device = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    bool passed = false;

    if (!expected || !actual)
        goto cleanup;
    for (size_t index = 0; index < copy_size; ++index)
        expected[index] = static_cast<unsigned char>((index * 23u + 5u) & 0xffu);

    do {
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned), copy_size,
                          cudaHostAllocDefault));
        std::memcpy(pinned, expected, copy_size);
        TRY(cudaMalloc(&device, copy_size));
        TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        TRY(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        for (unsigned int index = 0; index < 4; ++index) {
            TRY(cudaMemcpyAsync(device, pinned, copy_size,
                                cudaMemcpyHostToDevice, stream));
        }
        TRY(cudaEventRecord(ready, stream));
        /* Freeing active pinned storage must make its in-flight use safe. */
        TRY(cudaFreeHost(pinned));
        pinned = nullptr;
        TRY(cudaEventSynchronize(ready));
        TRY(cudaMemcpy(actual, device, copy_size, cudaMemcpyDeviceToHost));
        if (std::memcmp(actual, expected, copy_size) != 0) {
            std::fprintf(stderr, "free-after-pending pinned H2D data differs\n");
            goto cleanup;
        }

        TRY(cudaMalloc(&pending_device, copy_size));
        TRY(cudaMemsetAsync(pending_device, 0x6d, copy_size, stream));
        TRY(cudaEventRecord(ready, stream));
        TRY(cudaFree(pending_device));
        pending_device = nullptr;
        TRY(cudaEventSynchronize(ready));
        passed = true;
    } while (false);

    if (passed)
        std::printf("PASS pinned host free with an in-flight copy\n");

cleanup:
    if (stream) (void)cudaStreamSynchronize(stream);
    if (ready) (void)cudaEventDestroy(ready);
    if (stream) (void)cudaStreamDestroy(stream);
    if (pending_device) (void)cudaFree(pending_device);
    if (device) (void)cudaFree(device);
    if (pinned) (void)cudaFreeHost(pinned);
    std::free(actual);
    std::free(expected);
    return passed;
}

bool test_pinned_host_to_host_ordering_and_bounds()
{
    constexpr size_t payload_size = 1u << 20;
    constexpr size_t storage_size = payload_size + 2;
    unsigned char *pinned_readback = nullptr;
    unsigned char *pinned_explicit = nullptr;
    unsigned char *pinned_inferred = nullptr;
    unsigned char *pinned_sync = nullptr;
    unsigned char *device = nullptr;
    cudaStream_t stream = nullptr;
    bool passed = false;

    do {
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_readback),
                          storage_size, cudaHostAllocDefault));
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_explicit),
                          storage_size, cudaHostAllocDefault));
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_inferred),
                          storage_size, cudaHostAllocDefault));
        TRY(cudaHostAlloc(reinterpret_cast<void **>(&pinned_sync),
                          storage_size, cudaHostAllocDefault));
        std::memset(pinned_readback, byte_guard, storage_size);
        std::memset(pinned_explicit, byte_guard, storage_size);
        std::memset(pinned_inferred, byte_guard, storage_size);
        std::memset(pinned_sync, byte_guard, storage_size);

        TRY(cudaMalloc(&device, payload_size));
        TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        /* The readback is pending in this stream when the CPU H2H copy is
         * issued. It must wait for the D2H before consuming the pinned bytes. */
        TRY(cudaMemsetAsync(device, 0x6a, payload_size, stream));
        TRY(cudaMemcpyAsync(pinned_readback + 1, device, payload_size,
                            cudaMemcpyDeviceToHost, stream));
        TRY(cudaMemcpyAsync(pinned_explicit + 1, pinned_readback + 1,
                            payload_size, cudaMemcpyHostToHost, stream));
        for (size_t index = 0; index < payload_size; ++index) {
            if (pinned_explicit[index + 1] != 0x6a) {
                std::fprintf(stderr,
                             "same-stream explicit H2H read stale byte %zu\n",
                             index);
                goto cleanup;
            }
        }

        /* The same ordering requirement applies when cudaMemcpyDefault infers
         * host-to-host from the two pinned endpoint ranges. */
        TRY(cudaMemsetAsync(device, 0x39, payload_size, stream));
        TRY(cudaMemcpyAsync(pinned_readback + 1, device, payload_size,
                            cudaMemcpyDeviceToHost, stream));
        TRY(cudaMemcpyAsync(pinned_inferred + 1, pinned_readback + 1,
                            payload_size, cudaMemcpyDefault, stream));
        for (size_t index = 0; index < payload_size; ++index) {
            if (pinned_inferred[index + 1] != 0x39) {
                std::fprintf(stderr,
                             "same-stream inferred H2H read stale byte %zu\n",
                             index);
                goto cleanup;
            }
        }

        /* The synchronous API uses the legacy NULL stream and must likewise
         * see a D2H queued there before it copies from the pinned host range. */
        TRY(cudaMemsetAsync(device, 0xc4, payload_size, nullptr));
        TRY(cudaMemcpyAsync(pinned_readback + 1, device, payload_size,
                            cudaMemcpyDeviceToHost, nullptr));
        TRY(cudaMemcpy(pinned_sync + 1, pinned_readback + 1, payload_size,
                       cudaMemcpyDefault));
        for (size_t index = 0; index < payload_size; ++index) {
            if (pinned_sync[index + 1] != 0xc4) {
                std::fprintf(stderr,
                             "legacy-stream inferred H2H read stale byte %zu\n",
                             index);
                goto cleanup;
            }
        }

        if (pinned_readback[0] != byte_guard ||
            pinned_readback[storage_size - 1] != byte_guard ||
            pinned_explicit[0] != byte_guard ||
            pinned_explicit[storage_size - 1] != byte_guard ||
            pinned_inferred[0] != byte_guard ||
            pinned_inferred[storage_size - 1] != byte_guard ||
            pinned_sync[0] != byte_guard ||
            pinned_sync[storage_size - 1] != byte_guard) {
            std::fprintf(stderr, "pinned H2H copy changed an endpoint guard\n");
            goto cleanup;
        }

        /* Interior pointers are valid, but a range that crosses either
         * pinned allocation boundary must fail before touching host memory. */
        if (!expect(cudaMemcpyAsync(pinned_explicit + 1,
                                   pinned_readback + storage_size - 1, 2,
                                   cudaMemcpyHostToHost, stream),
                    cudaErrorInvalidValue, "pinned H2H source overrun")) {
            goto cleanup;
        }
        if (!expect(cudaMemcpyAsync(pinned_inferred + storage_size - 1,
                                   pinned_readback + 1, 2,
                                   cudaMemcpyDefault, stream),
                    cudaErrorInvalidValue, "pinned H2H destination overrun")) {
            goto cleanup;
        }
        if (pinned_explicit[0] != byte_guard ||
            pinned_explicit[storage_size - 1] != byte_guard ||
            pinned_inferred[0] != byte_guard ||
            pinned_inferred[storage_size - 1] != byte_guard) {
            std::fprintf(stderr, "rejected pinned H2H copy changed a guard\n");
            goto cleanup;
        }

        /* Address 1 is deliberately unregistered and unmapped on macOS. Both
         * synchronous and asynchronous H2H calls must reject it safely. */
        void *invalid_host_destination = reinterpret_cast<void *>(
            static_cast<std::uintptr_t>(1));
        const void *invalid_host_source = invalid_host_destination;
        if (!expect(cudaMemcpy(pinned_sync + 1, invalid_host_source, 1,
                               cudaMemcpyHostToHost),
                    cudaErrorInvalidValue, "unmapped synchronous H2H source")) {
            goto cleanup;
        }
        if (!expect(cudaMemcpyAsync(invalid_host_destination,
                                   pinned_readback + 1, 1,
                                   cudaMemcpyDefault, stream),
                    cudaErrorInvalidValue, "unmapped inferred H2H destination")) {
            goto cleanup;
        }

        passed = true;
    } while (false);

    if (passed)
        std::printf("PASS pinned H2H stream ordering, interior bounds, guards, "
                    "and invalid host pointer checks\n");

cleanup:
    if (stream) (void)cudaStreamSynchronize(stream);
    if (stream) (void)cudaStreamDestroy(stream);
    if (device) (void)cudaFree(device);
    if (pinned_sync) (void)cudaFreeHost(pinned_sync);
    if (pinned_inferred) (void)cudaFreeHost(pinned_inferred);
    if (pinned_explicit) (void)cudaFreeHost(pinned_explicit);
    if (pinned_readback) (void)cudaFreeHost(pinned_readback);
    return passed;
}

bool test_pinned_allocation_contract()
{
    unsigned char stack_memory[32] = {};
    void *allocation = nullptr;
    void *device_alias = nullptr;
    bool passed = false;

    if (!expect(cudaHostAlloc(&allocation, sizeof(stack_memory),
                              cudaHostAllocMapped),
                cudaSuccess, "mapped host allocation"))
        goto cleanup;
    if (!allocation) {
        std::fprintf(stderr, "mapped cudaHostAlloc returned a null pointer\n");
        goto cleanup;
    }
    if (!expect(cudaHostGetDevicePointer(&device_alias, allocation, 0),
                cudaSuccess, "mapped host device alias") || !device_alias) {
        std::fprintf(stderr, "mapped host allocation has no device alias\n");
        goto cleanup;
    }
    if (!expect(cudaFreeHost(allocation), cudaSuccess,
                "free mapped pinned base"))
        goto cleanup;
    allocation = nullptr;

    if (!expect(cudaHostAlloc(&allocation, sizeof(stack_memory),
                              cudaHostAllocMapped | cudaHostAllocPortable),
                cudaSuccess, "portable mapped host allocation"))
        goto cleanup;
    if (!allocation) {
        std::fprintf(stderr, "portable mapped cudaHostAlloc returned a null pointer\n");
        goto cleanup;
    }
    if (!expect(cudaFreeHost(allocation), cudaSuccess,
                "free portable mapped pinned base"))
        goto cleanup;
    allocation = nullptr;

    if (!expect(cudaHostAlloc(&allocation, sizeof(stack_memory),
                              cudaHostAllocWriteCombined),
                cudaErrorNotSupported, "unsupported write-combined host flag"))
        goto cleanup;
    if (allocation != nullptr) {
        std::fprintf(stderr, "failed cudaHostAlloc returned a host pointer\n");
        goto cleanup;
    }
    if (!expect(cudaHostAlloc(&allocation, sizeof(stack_memory), 0x80000000u),
                cudaErrorInvalidValue, "unknown host allocation flag"))
        goto cleanup;
    if (allocation != nullptr) {
        std::fprintf(stderr, "invalid cudaHostAlloc returned a host pointer\n");
        goto cleanup;
    }
    if (!expect(cudaFreeHost(stack_memory), cudaErrorInvalidValue,
                "free pageable stack memory"))
        goto cleanup;
    if (!expect(cudaHostAlloc(&allocation, sizeof(stack_memory),
                              cudaHostAllocPortable),
                cudaSuccess, "portable pinned allocation"))
        goto cleanup;
    if (!expect(cudaFreeHost(static_cast<unsigned char *>(allocation) + 1),
                cudaErrorInvalidValue, "free interior host pointer"))
        goto cleanup;
    if (!expect(cudaGetLastError(), cudaErrorInvalidValue,
                "pinned allocation error status"))
        goto cleanup;
    if (!expect(cudaFreeHost(allocation), cudaSuccess, "free pinned base"))
        goto cleanup;
    allocation = nullptr;
    passed = true;

cleanup:
    if (allocation) (void)cudaFreeHost(allocation);
    return passed;
}

} // namespace

int main()
{
    if (!test_culink_entrypoint_resolution())
        return 1;
    if (!test_memory_info())
        return 1;
    if (!test_copy_kernel_chain())
        return 1;
    if (!test_graph_raw_kernel_chain_event_boundary())
        return 1;
    if (!test_unaligned_byte_copies_and_fills())
        return 1;
    if (!test_default_stream_and_pageable_staging())
        return 1;
    if (!test_large_pageable_upload())
        return 1;
    if (!test_ptds_copy_and_fill())
        return 1;
    if (!test_pending_pinned_free())
        return 1;
    if (!test_pinned_host_to_host_ordering_and_bounds())
        return 1;
    if (!test_pinned_allocation_contract())
        return 1;
    std::puts("PASS CUDA async memory regression suite");
    return 0;
}
