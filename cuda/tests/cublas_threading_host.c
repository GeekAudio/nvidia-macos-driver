#define _DARWIN_C_SOURCE 1

#include "cuda.h"
#include "cuda_runtime_api.h"
#include "cublas_v2.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { WORKER_COUNT = 8, WORKER_ITERATIONS = 120 };

static int g_fake_context;
static atomic_uint g_next_module = 1;
static atomic_uint g_module_unloads;
static pthread_mutex_t g_stream_gate_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_stream_gate_changed = PTHREAD_COND_INITIALIZER;
static int g_block_stream_flags;
static int g_stream_flags_entered;
static int g_release_stream_flags;

CUresult cuInit(unsigned int flags)
{
    return flags == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuCtxGetCurrent(CUcontext *context)
{
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    *context = (CUcontext)(uintptr_t)&g_fake_context;
    return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void)
{
    return CUDA_SUCCESS;
}

CUresult cuStreamGetFlags(CUstream stream, unsigned int *flags)
{
    if (!stream || !flags)
        return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&g_stream_gate_mutex);
    if (g_block_stream_flags) {
        g_stream_flags_entered = 1;
        pthread_cond_broadcast(&g_stream_gate_changed);
        while (!g_release_stream_flags)
            pthread_cond_wait(&g_stream_gate_changed, &g_stream_gate_mutex);
        g_block_stream_flags = 0;
    }
    pthread_mutex_unlock(&g_stream_gate_mutex);
    *flags = 0;
    return CUDA_SUCCESS;
}

CUresult cuStreamSynchronize(CUstream stream)
{
    (void)stream;
    return CUDA_SUCCESS;
}

CUresult cuModuleLoad(CUmodule *module, const char *path)
{
    if (!module || !path)
        return CUDA_ERROR_INVALID_VALUE;
    unsigned int value = atomic_fetch_add_explicit(&g_next_module, 1,
                                                    memory_order_relaxed);
    *module = (CUmodule)(uintptr_t)(value + 1u);
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction *function, CUmodule module,
                             const char *name)
{
    if (!function || !module || !name)
        return CUDA_ERROR_INVALID_VALUE;
    unsigned int value = atomic_fetch_add_explicit(&g_next_module, 1,
                                                    memory_order_relaxed);
    *function = (CUfunction)(uintptr_t)(value + 1u);
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule module)
{
    if (!module)
        return CUDA_ERROR_INVALID_HANDLE;
    atomic_fetch_add_explicit(&g_module_unloads, 1, memory_order_relaxed);
    return CUDA_SUCCESS;
}

cudaError_t CUDARTAPI cudaFree(void *device_pointer)
{
    (void)device_pointer;
    return cudaSuccess;
}

typedef struct worker_state {
    cublasHandle_t handle;
    unsigned int id;
    int failed;
    cublasStatus_t destroy_status;
} worker_state;

static int stream_is_known(cudaStream_t stream)
{
    for (unsigned int index = 0; index < WORKER_COUNT; ++index) {
        cudaStream_t expected =
            (cudaStream_t)(uintptr_t)(UINT64_C(0x1000) + index * 16u);
        if (stream == expected)
            return 1;
    }
    return 0;
}

static void *exercise_shared_handle(void *opaque)
{
    worker_state *worker = opaque;
    cudaStream_t own_stream =
        (cudaStream_t)(uintptr_t)(UINT64_C(0x1000) + worker->id * 16u);
    for (unsigned int iteration = 0; iteration < WORKER_ITERATIONS; ++iteration) {
        cublasPointerMode_t pointer_mode;
        cublasMath_t math_mode;
        cudaStream_t observed_stream = NULL;
        cublasStatus_t status = cublasSetPointerMode(
            worker->handle, (iteration & 1u) ? CUBLAS_POINTER_MODE_HOST
                                              : CUBLAS_POINTER_MODE_DEVICE);
        if (status != CUBLAS_STATUS_SUCCESS ||
            cublasGetPointerMode(worker->handle, &pointer_mode) !=
                CUBLAS_STATUS_SUCCESS ||
            (pointer_mode != CUBLAS_POINTER_MODE_HOST &&
             pointer_mode != CUBLAS_POINTER_MODE_DEVICE) ||
            cublasSetMathMode(worker->handle,
                              (iteration & 1u) ? CUBLAS_DEFAULT_MATH
                                              : CUBLAS_TF32_TENSOR_OP_MATH) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasGetMathMode(worker->handle, &math_mode) !=
                CUBLAS_STATUS_SUCCESS ||
            (math_mode != CUBLAS_DEFAULT_MATH &&
             math_mode != CUBLAS_TF32_TENSOR_OP_MATH) ||
            cublasSetStream(worker->handle, own_stream) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasGetStream(worker->handle, &observed_stream) !=
                CUBLAS_STATUS_SUCCESS ||
            !stream_is_known(observed_stream)) {
            worker->failed = 1;
            return NULL;
        }
    }
    return NULL;
}

static void *create_destroy_handles(void *opaque)
{
    worker_state *worker = opaque;
    for (unsigned int iteration = 0; iteration < WORKER_ITERATIONS / 3u;
         ++iteration) {
        cublasHandle_t handle = NULL;
        cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS || !handle ||
            cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasGetPointerMode(handle, &mode) != CUBLAS_STATUS_SUCCESS ||
            mode != CUBLAS_POINTER_MODE_DEVICE ||
            cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) {
            worker->failed = 1;
            return NULL;
        }
    }
    return NULL;
}

static void *blocked_stream_update(void *opaque)
{
    worker_state *worker = opaque;
    cudaStream_t stream = (cudaStream_t)(uintptr_t)UINT64_C(0x2000);
    if (cublasSetStream(worker->handle, stream) != CUBLAS_STATUS_SUCCESS)
        worker->failed = 1;
    return NULL;
}

static void *destroy_handle(void *opaque)
{
    worker_state *worker = opaque;
    worker->destroy_status = cublasDestroy(worker->handle);
    return NULL;
}

static void *probe_handle_while_destroying(void *opaque)
{
    worker_state *worker = opaque;
    cudaStream_t stream = NULL;
    cublasStatus_t status = cublasGetStream(worker->handle, &stream);
    if (status != CUBLAS_STATUS_SUCCESS &&
        status != CUBLAS_STATUS_NOT_INITIALIZED)
        worker->failed = 1;
    if (status == CUBLAS_STATUS_SUCCESS && !stream_is_known(stream) &&
        stream != (cudaStream_t)(uintptr_t)UINT64_C(0x2000))
        worker->failed = 1;
    return NULL;
}

static int create_fixture_cubin(char path[static 32])
{
    strcpy(path, "/tmp/nvk-cublas-thread-XXXXXX");
    int fd = mkstemp(path);
    if (fd < 0)
        return 0;
    const char payload[] = "host fixture cubin placeholder";
    int ok = write(fd, payload, sizeof(payload)) == (ssize_t)sizeof(payload);
    close(fd);
    return ok;
}

int main(void)
{
    char cubin_path[32];
    if (!create_fixture_cubin(cubin_path) ||
        setenv("NVK_CUDA_GEMM_CUBIN", cubin_path, 1) != 0) {
        perror("prepare fake cuBLAS cubin");
        return 1;
    }

    cublasHandle_t shared_handle = NULL;
    if (cublasCreate(&shared_handle) != CUBLAS_STATUS_SUCCESS ||
        !shared_handle) {
        fprintf(stderr, "create shared handle failed\n");
        unlink(cubin_path);
        return 1;
    }

    pthread_t threads[WORKER_COUNT];
    worker_state workers[WORKER_COUNT] = {0};
    for (unsigned int index = 0; index < WORKER_COUNT; ++index) {
        workers[index].handle = shared_handle;
        workers[index].id = index;
        if (pthread_create(&threads[index], NULL, exercise_shared_handle,
                           &workers[index]) != 0) {
            fprintf(stderr, "create shared worker %u failed\n", index);
            return 1;
        }
    }
    int failed = 0;
    for (unsigned int index = 0; index < WORKER_COUNT; ++index) {
        void *result = NULL;
        if (pthread_join(threads[index], &result) != 0 || result != NULL ||
            workers[index].failed)
            failed = 1;
    }

    worker_state registry_workers[WORKER_COUNT] = {0};
    for (unsigned int index = 0; index < WORKER_COUNT; ++index) {
        registry_workers[index].id = index;
        if (pthread_create(&threads[index], NULL, create_destroy_handles,
                           &registry_workers[index]) != 0) {
            fprintf(stderr, "create registry worker %u failed\n", index);
            return 1;
        }
    }
    for (unsigned int index = 0; index < WORKER_COUNT; ++index) {
        void *result = NULL;
        if (pthread_join(threads[index], &result) != 0 || result != NULL ||
            registry_workers[index].failed)
            failed = 1;
    }

    pthread_mutex_lock(&g_stream_gate_mutex);
    g_block_stream_flags = 1;
    g_stream_flags_entered = 0;
    g_release_stream_flags = 0;
    pthread_mutex_unlock(&g_stream_gate_mutex);
    worker_state blocked = {.handle = shared_handle};
    pthread_t blocked_thread;
    if (pthread_create(&blocked_thread, NULL, blocked_stream_update,
                       &blocked) != 0) {
        fprintf(stderr, "create blocked stream worker failed\n");
        return 1;
    }
    pthread_mutex_lock(&g_stream_gate_mutex);
    while (!g_stream_flags_entered)
        pthread_cond_wait(&g_stream_gate_changed, &g_stream_gate_mutex);
    pthread_mutex_unlock(&g_stream_gate_mutex);

    worker_state destroyer = {.handle = shared_handle,
                              .destroy_status = CUBLAS_STATUS_INTERNAL_ERROR};
    worker_state probe = {.handle = shared_handle};
    pthread_t destroy_thread;
    pthread_t probe_thread;
    if (pthread_create(&destroy_thread, NULL, destroy_handle, &destroyer) != 0 ||
        pthread_create(&probe_thread, NULL, probe_handle_while_destroying,
                       &probe) != 0) {
        fprintf(stderr, "create handle teardown workers failed\n");
        return 1;
    }

    pthread_mutex_lock(&g_stream_gate_mutex);
    g_release_stream_flags = 1;
    pthread_cond_broadcast(&g_stream_gate_changed);
    pthread_mutex_unlock(&g_stream_gate_mutex);
    if (pthread_join(blocked_thread, NULL) != 0 ||
        pthread_join(probe_thread, NULL) != 0 ||
        pthread_join(destroy_thread, NULL) != 0 || blocked.failed ||
        probe.failed || destroyer.destroy_status != CUBLAS_STATUS_SUCCESS)
        failed = 1;
    if (cublasGetStream(shared_handle, &(cudaStream_t){0}) !=
        CUBLAS_STATUS_NOT_INITIALIZED)
        failed = 1;

    unlink(cubin_path);
    if (failed)
        return 1;
    printf("PASS classic cuBLAS host threading: shared handle, registry stress, "
           "in-flight destroy (%u module unloads)\n",
           atomic_load_explicit(&g_module_unloads, memory_order_relaxed));
    return 0;
}
