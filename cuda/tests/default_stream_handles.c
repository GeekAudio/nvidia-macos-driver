#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COPY_BYTES (32u * 1024u * 1024u)
#define REPEATED_COPIES 16u

static int check_driver(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed with Driver result %d\n", operation, result);
    return 0;
}

static int expect_driver(CUresult result,
                         CUresult expected,
                         const char *operation)
{
    if (result == expected)
        return 1;
    fprintf(stderr, "%s returned Driver result %d, expected %d\n",
            operation, result, expected);
    return 0;
}

static int expect_context(CUstream stream, CUcontext expected)
{
    CUcontext actual = NULL;
    if (!check_driver(cuStreamGetCtx(stream, &actual), "cuStreamGetCtx"))
        return 0;
    if (actual == expected)
        return 1;
    fprintf(stderr, "stream %p resolved to context %p, expected %p\n",
            (void *)stream, (void *)actual, (void *)expected);
    return 0;
}

static int expect_flags_and_priority(CUstream stream, unsigned int expected_flags)
{
    unsigned int flags = ~0u;
    int priority = -1;
    if (!check_driver(cuStreamGetFlags(stream, &flags), "cuStreamGetFlags") ||
        !check_driver(cuStreamGetPriority(stream, &priority),
                      "cuStreamGetPriority"))
        return 0;
    if (flags != expected_flags || priority != 0) {
        fprintf(stderr, "stream %p has flags 0x%x and priority %d\n",
                (void *)stream, flags, priority);
        return 0;
    }
    return 1;
}

static int enqueue_repeated_uploads(CUdeviceptr destination,
                                    const void *source,
                                    CUstream stream)
{
    for (unsigned int index = 0; index < REPEATED_COPIES; ++index)
        if (!check_driver(cuMemcpyHtoDAsync_v2(destination, source,
                                              COPY_BYTES, stream),
                          "cuMemcpyHtoDAsync_v2(repeated)"))
            return 0;
    return 1;
}

int main(void)
{
    CUdevice device = -1;
    CUcontext context = NULL;
    CUcontext stream_context = NULL;
    CUstream blocking_stream = NULL;
    CUstream nonblocking_stream = NULL;
    CUevent event = NULL;
    void *host_large = NULL;
    void *host_small = NULL;
    void *runtime_host = NULL;
    void *runtime_device = NULL;
    CUdeviceptr device_large = 0;
    CUdeviceptr device_small = 0;
    CUdeviceptr device_copy = 0;
    unsigned char actual[64] = {0};
    int retained_primary = 0;
    int passed = 0;

    if (!check_driver(cuInit(0), "cuInit") ||
        !check_driver(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check_driver(cuDevicePrimaryCtxRetain(&context, device),
                      "cuDevicePrimaryCtxRetain"))
        goto cleanup;
    retained_primary = 1;
    if (!check_driver(cuCtxSetCurrent(context), "cuCtxSetCurrent"))
        goto cleanup;

    if (!check_driver(cuCtxGetCurrent(&stream_context), "cuCtxGetCurrent") ||
        stream_context != context ||
        !expect_context(NULL, context) ||
        !expect_context(CU_STREAM_LEGACY, context) ||
        !expect_context(CU_STREAM_PER_THREAD, context) ||
        !expect_flags_and_priority(NULL, CU_STREAM_DEFAULT) ||
        !expect_flags_and_priority(CU_STREAM_LEGACY, CU_STREAM_DEFAULT) ||
        !expect_flags_and_priority(CU_STREAM_PER_THREAD, CU_STREAM_DEFAULT))
        goto cleanup;

    if (!expect_driver(cuStreamDestroy_v2(CU_STREAM_LEGACY),
                       CUDA_ERROR_INVALID_HANDLE,
                       "destroy legacy default stream") ||
        !expect_driver(cuStreamDestroy_v2(CU_STREAM_PER_THREAD),
                       CUDA_ERROR_INVALID_HANDLE,
                       "destroy per-thread default stream"))
        goto cleanup;

    int least = 1, greatest = -1, supports_priorities = -1;
    if (!check_driver(cuCtxGetStreamPriorityRange(&least, &greatest),
                      "query driver stream priority range") ||
        least != 0 || greatest != 0 ||
        !check_driver(cuDeviceGetAttribute(&supports_priorities,
                         CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED, device),
                      "query device stream priority support") ||
        supports_priorities != 0)
        goto cleanup;

    if (!check_driver(cuStreamCreateWithPriority(&blocking_stream,
                                                CU_STREAM_DEFAULT, 5),
                      "create blocking stream") ||
        !check_driver(cuStreamCreateWithPriority(&nonblocking_stream,
                                                CU_STREAM_NON_BLOCKING, -5),
                      "create non-blocking stream") ||
        !expect_flags_and_priority(blocking_stream, CU_STREAM_DEFAULT) ||
        !expect_flags_and_priority(nonblocking_stream, CU_STREAM_NON_BLOCKING) ||
        !check_driver(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING),
                      "cuEventCreate"))
        goto cleanup;

    if (!check_driver(cuMemHostAlloc(&host_large, COPY_BYTES, 0),
                      "allocate large pinned host buffer") ||
        !check_driver(cuMemHostAlloc(&host_small, sizeof(actual), 0),
                      "allocate small pinned host buffer") ||
        !check_driver(cuMemAlloc_v2(&device_large, COPY_BYTES),
                      "allocate large device buffer") ||
        !check_driver(cuMemAlloc_v2(&device_small, sizeof(actual)),
                      "allocate small device buffer") ||
        !check_driver(cuMemAlloc_v2(&device_copy, sizeof(actual)),
                      "allocate copy device buffer"))
        goto cleanup;

    for (size_t index = 0; index < COPY_BYTES; ++index)
        ((unsigned char *)host_large)[index] = (unsigned char)(index * 37u + 11u);
    for (size_t index = 0; index < sizeof(actual); ++index)
        ((unsigned char *)host_small)[index] = (unsigned char)(index * 13u + 7u);

    /* A blocking ordinary stream is independent of this thread's implicit
     * stream. The legacy stream, however, tracks the blocking stream's serial. */
    if (!enqueue_repeated_uploads(device_large, host_large, blocking_stream) ||
        !expect_driver(cuStreamQuery(CU_STREAM_PER_THREAD), CUDA_SUCCESS,
                       "per-thread query independent of ordinary stream") ||
        !expect_driver(cuStreamQuery(CU_STREAM_LEGACY), CUDA_ERROR_NOT_READY,
                       "legacy query includes blocking stream") ||
        !expect_driver(cuStreamQuery(blocking_stream), CUDA_ERROR_NOT_READY,
                       "blocking stream query while uploads are pending") ||
        !check_driver(cuStreamSynchronize(CU_STREAM_LEGACY),
                      "legacy synchronize waits for blocking stream") ||
        !check_driver(cuStreamQuery(blocking_stream),
                      "blocking stream query after legacy sync"))
        goto cleanup;

    /* Non-blocking streams do not participate in the legacy stream barrier. */
    if (!enqueue_repeated_uploads(device_large, host_large, nonblocking_stream) ||
        !check_driver(cuStreamQuery(CU_STREAM_LEGACY),
                      "legacy query excludes non-blocking stream") ||
        !expect_driver(cuStreamQuery(nonblocking_stream), CUDA_ERROR_NOT_READY,
                       "non-blocking stream query while uploads are pending") ||
        !check_driver(cuStreamSynchronize(nonblocking_stream),
                      "synchronize non-blocking stream"))
        goto cleanup;

    /* Per-thread default stream work has its own serial, but it is a blocking
     * stream with respect to the legacy default stream. */
    if (!enqueue_repeated_uploads(device_large, host_large,
                                  CU_STREAM_PER_THREAD) ||
        !expect_driver(cuStreamQuery(CU_STREAM_PER_THREAD),
                       CUDA_ERROR_NOT_READY,
                       "per-thread stream query while uploads are pending") ||
        !expect_driver(cuStreamQuery(CU_STREAM_LEGACY), CUDA_ERROR_NOT_READY,
                       "legacy query includes per-thread stream") ||
        !check_driver(cuStreamSynchronize(CU_STREAM_LEGACY),
                      "legacy synchronize waits for per-thread stream"))
        goto cleanup;

    if (!check_driver(cuMemcpyHtoDAsync_v2(device_small, host_small,
                                           sizeof(actual),
                                           CU_STREAM_PER_THREAD),
                      "per-thread pinned upload") ||
        !check_driver(cuEventRecord(event, CU_STREAM_PER_THREAD),
                      "record per-thread event") ||
        !check_driver(cuStreamWaitEvent(CU_STREAM_LEGACY, event, 0),
                      "legacy waits for per-thread event") ||
        !check_driver(cuMemcpyDtoDAsync_v2(device_copy, device_small,
                                           sizeof(actual), CU_STREAM_LEGACY),
                      "legacy D2D copy") ||
        !check_driver(cuStreamSynchronize(CU_STREAM_LEGACY),
                      "synchronize legacy token") ||
        !check_driver(cuMemcpyDtoH_v2(actual, device_copy, sizeof(actual)),
                      "read copied bytes"))
        goto cleanup;
    if (memcmp(actual, host_small, sizeof(actual)) != 0) {
        fprintf(stderr, "per-thread-to-legacy event dependency changed data\n");
        goto cleanup;
    }

    if (!check_driver(cuMemcpyHtoDAsync_v2(device_small, host_small,
                                           sizeof(actual), CU_STREAM_LEGACY),
                      "legacy pinned upload") ||
        !check_driver(cuEventRecord(event, CU_STREAM_LEGACY),
                      "record legacy event") ||
        !check_driver(cuStreamWaitEvent(CU_STREAM_PER_THREAD, event, 0),
                      "per-thread waits for legacy event") ||
        !check_driver(cuMemcpyDtoDAsync_v2(device_copy, device_small,
                                           sizeof(actual),
                                           CU_STREAM_PER_THREAD),
                      "per-thread D2D copy") ||
        !check_driver(cuStreamSynchronize(CU_STREAM_PER_THREAD),
                      "synchronize per-thread token") ||
        !check_driver(cuMemcpyDtoH_v2(actual, device_copy, sizeof(actual)),
                      "read copied bytes after legacy event"))
        goto cleanup;
    if (memcmp(actual, host_small, sizeof(actual)) != 0) {
        fprintf(stderr, "legacy-to-per-thread event dependency changed data\n");
        goto cleanup;
    }

    /* Exercise the original Runtime entry point that exposed the invalid
     * handle regression in an upstream CUDA backend. */
    if (cudaMallocHost(&runtime_host, sizeof(actual)) != cudaSuccess ||
        cudaMalloc(&runtime_device, sizeof(actual)) != cudaSuccess) {
        fprintf(stderr, "Runtime allocation for per-thread copy failed\n");
        goto cleanup;
    }
    memcpy(runtime_host, host_small, sizeof(actual));
    unsigned int runtime_stream_flags = ~0u;
    if (cudaStreamGetFlags(cudaStreamPerThread, &runtime_stream_flags) !=
            cudaSuccess ||
        runtime_stream_flags != CU_STREAM_DEFAULT ||
        cudaMemcpyAsync(runtime_device, runtime_host, sizeof(actual),
                        cudaMemcpyHostToDevice, cudaStreamPerThread) !=
            cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpy(actual, runtime_device, sizeof(actual),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        memcmp(actual, runtime_host, sizeof(actual)) != 0 ||
        cudaStreamDestroy(cudaStreamPerThread) != cudaErrorInvalidResourceHandle) {
        fprintf(stderr, "Runtime cudaMemcpyAsync with cudaStreamPerThread failed\n");
        goto cleanup;
    }

    if (!check_driver(cuStreamSynchronize(NULL), "synchronize NULL legacy stream") ||
        !check_driver(cuStreamQuery(CU_STREAM_LEGACY),
                      "query legacy token after completion") ||
        !check_driver(cuStreamQuery(CU_STREAM_PER_THREAD),
                      "query per-thread token after completion"))
        goto cleanup;

    puts("PASS legacy, per-thread, and explicit stream serials, queries, flags, "
         "event dependencies, and non-destroyable implicit handles");
    passed = 1;

cleanup:
    if (context)
        (void)cuStreamSynchronize(NULL);
    if (nonblocking_stream)
        (void)cuStreamSynchronize(nonblocking_stream);
    if (blocking_stream)
        (void)cuStreamSynchronize(blocking_stream);
    if (event)
        (void)cuEventDestroy_v2(event);
    if (nonblocking_stream)
        (void)cuStreamDestroy_v2(nonblocking_stream);
    if (blocking_stream)
        (void)cuStreamDestroy_v2(blocking_stream);
    if (device_copy)
        (void)cuMemFree_v2(device_copy);
    if (device_small)
        (void)cuMemFree_v2(device_small);
    if (device_large)
        (void)cuMemFree_v2(device_large);
    if (runtime_device)
        (void)cudaFree(runtime_device);
    if (runtime_host)
        (void)cudaFreeHost(runtime_host);
    if (host_small)
        (void)cuMemFreeHost(host_small);
    if (host_large)
        (void)cuMemFreeHost(host_large);
    if (retained_primary) {
        (void)cuCtxSetCurrent(NULL);
        (void)cuDevicePrimaryCtxRelease_v2(device);
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
