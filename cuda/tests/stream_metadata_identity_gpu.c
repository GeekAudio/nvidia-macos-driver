#include "cuda.h"
#include "cuda_runtime_api.h"

#include <stdbool.h>
#include <pthread.h>
#include <stdio.h>

static CUresult (*const nvk_client_stream_get_id)(
    CUstream, unsigned long long *) = cuStreamGetId;
static CUresult (*const nvk_client_get_proc_address_v2)(
    const char *, void **, int, uint64_t,
    CUdriverProcAddressQueryResult *) = cuGetProcAddress_v2;

/* The resolver checks below call both named ABIs regardless of client mode. */
#undef cuStreamGetId
#undef cuStreamGetDevice
#undef cuGetProcAddress_v2
#undef cuGetProcAddress

struct WorkerResult {
    cudaError_t error;
    unsigned long long id;
};

static void report_cuda(cudaError_t error, const char *operation)
{
    if (error != cudaSuccess)
        fprintf(stderr, "%s failed: %s (%d)\n", operation,
                cudaGetErrorString(error), (int)error);
}

static void report_driver(CUresult result, const char *operation)
{
    if (result != CUDA_SUCCESS) {
        const char *description = "unknown driver error";
        (void)cuGetErrorString(result, &description);
        fprintf(stderr, "%s failed: %s (%d)\n", operation, description, result);
    }
}

static void *query_thread_default_stream(void *opaque)
{
    struct WorkerResult *result = opaque;
    unsigned long long first = 0;
    unsigned long long repeated = 0;
    result->error = cudaSetDevice(0);
    if (result->error == cudaSuccess)
        result->error = cudaStreamGetId(cudaStreamPerThread, &first);
    if (result->error == cudaSuccess)
        result->error = cudaStreamGetId(cudaStreamPerThread, &repeated);
    if (result->error == cudaSuccess && first != repeated)
        result->error = cudaErrorUnknown;
    result->id = first;
    return NULL;
}

static int verify_stream_metadata_resolver(void)
{
    struct ResolverCase {
        const char *name;
        int since;
        int before_since;
        void *legacy;
        void *per_thread;
    } cases[] = {
        { "cuStreamGetId", 12000, 11999,
          (void *)cuStreamGetId, (void *)cuStreamGetId_ptsz },
        { "cuStreamGetDevice", 12080, 12079,
          (void *)cuStreamGetDevice, (void *)cuStreamGetDevice_ptsz },
    };
    const uint64_t flags[] = {
        CU_GET_PROC_ADDRESS_DEFAULT,
        CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM
    };

    for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        void *function = (void *)1;
        CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SUCCESS;
        CUresult result = cuGetProcAddress_v2(
            cases[index].name, &function, cases[index].before_since,
            CU_GET_PROC_ADDRESS_DEFAULT, &status);
        if (result != CUDA_SUCCESS || function != NULL ||
            status != CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT) {
            fprintf(stderr, "%s did not enforce its version threshold\n",
                    cases[index].name);
            return 0;
        }

        for (size_t mode = 0; mode < sizeof(flags) / sizeof(flags[0]); ++mode) {
            function = NULL;
            status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
            result = cuGetProcAddress_v2(
                cases[index].name, &function, 12090, flags[mode], &status);
            void *expected = mode ? cases[index].per_thread
                                  : cases[index].legacy;
            if (result != CUDA_SUCCESS || !function || function != expected ||
                status != CU_GET_PROC_ADDRESS_SUCCESS) {
                fprintf(stderr, "%s returned the wrong %s entry point\n",
                        cases[index].name,
                        mode ? "PTDS" : "legacy-stream");
                return 0;
            }
        }
    }

#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
    void *expected_default = (void *)cuStreamGetId_ptsz;
#else
    void *expected_default = (void *)cuStreamGetId;
#endif
    void *function = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (nvk_client_get_proc_address_v2(
            "cuStreamGetId", &function, 12090,
            CU_GET_PROC_ADDRESS_DEFAULT, &status) != CUDA_SUCCESS ||
        function != expected_default || status != CU_GET_PROC_ADDRESS_SUCCESS) {
        fputs("compile-mode default resolver selected the wrong stream ABI\n",
              stderr);
        return 0;
    }

    function = (void *)1;
    if (cuGetProcAddress("cuStreamGetDevice", &function, 12079,
                         CU_GET_PROC_ADDRESS_DEFAULT) != CUDA_ERROR_NOT_FOUND ||
        function != NULL) {
        fputs("cuGetProcAddress did not reject a symbol below its minimum version\n",
              stderr);
        return 0;
    }
    puts("PASS: stream metadata resolver versions and legacy/PTDS entry points");
    return 1;
}

int main(void)
{
    int failed = 0;
    int current_device = -1;
    CUdevice driver_device = -1;
    CUcontext primary = NULL;
    CUcontext explicit_context = NULL;
    CUcontext popped = NULL;
    cudaStream_t explicit_stream = NULL;
    unsigned long long legacy_id = 0;
    unsigned long long runtime_default_id = 0;
    unsigned long long runtime_ptds_id = 0;
    unsigned long long driver_primary_ptds_id = 0;
    unsigned long long driver_explicit_ptds_id = 0;
    unsigned long long fresh_explicit_ptds_id = 0;
    unsigned long long explicit_id = 0;
    unsigned long long explicit_id_again = 0;
    unsigned long long recreated_id = 0;
    int stream_device = -1;
    struct WorkerResult thread_results[2] = { {0}, {0} };
    pthread_t threads[2];
    bool thread_started[2] = { false, false };

    cudaError_t runtime_error = cudaSetDevice(0);
    if (runtime_error != cudaSuccess) {
        report_cuda(runtime_error, "cudaSetDevice");
        return 1;
    }
    runtime_error = cudaGetDevice(&current_device);
    if (runtime_error != cudaSuccess) {
        report_cuda(runtime_error, "cudaGetDevice");
        return 1;
    }

    if (!verify_stream_metadata_resolver())
        return 1;

    runtime_error = cudaStreamGetId(cudaStreamLegacy, &legacy_id);
    if (runtime_error == cudaSuccess)
        runtime_error = cudaStreamGetId(NULL, &runtime_default_id);
    if (runtime_error != cudaSuccess) {
        report_cuda(runtime_error, "Runtime default stream ID query");
        failed = 1;
        goto cleanup;
    }

    runtime_error = cudaStreamGetId(cudaStreamPerThread, &runtime_ptds_id);
    if (runtime_error != cudaSuccess) {
        report_cuda(runtime_error, "runtime PTDS ID query");
        failed = 1;
        goto cleanup;
    }

    unsigned long long driver_default_id = 0;
    CUresult default_id_result = nvk_client_stream_get_id(NULL, &driver_default_id);
    if (default_id_result != CUDA_SUCCESS) {
        report_driver(default_id_result, "compiled-mode Driver default stream ID query");
        failed = 1;
        goto cleanup;
    }
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
    unsigned long long expected_default_id = runtime_ptds_id;
#else
    unsigned long long expected_default_id = legacy_id;
#endif
    if (driver_default_id != expected_default_id ||
        runtime_default_id != expected_default_id) {
        fputs("compiled-mode Driver default stream used the wrong identity\n",
              stderr);
        failed = 1;
        goto cleanup;
    }
    runtime_error = cudaStreamGetDevice(cudaStreamPerThread, &stream_device);
    if (runtime_error != cudaSuccess || stream_device != current_device) {
        report_cuda(runtime_error, "runtime PTDS device query");
        failed = 1;
        goto cleanup;
    }

    runtime_error = cudaStreamCreateWithFlags(&explicit_stream,
                                              cudaStreamNonBlocking);
    if (runtime_error == cudaSuccess)
        runtime_error = cudaStreamGetId(explicit_stream, &explicit_id);
    if (runtime_error == cudaSuccess)
        runtime_error = cudaStreamGetId(explicit_stream, &explicit_id_again);
    if (runtime_error == cudaSuccess && explicit_id != explicit_id_again)
        runtime_error = cudaErrorUnknown;
    if (runtime_error == cudaSuccess)
        runtime_error = cudaStreamGetDevice(explicit_stream, &stream_device);
    if (runtime_error != cudaSuccess || stream_device != current_device ||
        explicit_id == legacy_id || explicit_id == runtime_ptds_id) {
        report_cuda(runtime_error, "explicit stream metadata query");
        failed = 1;
        goto cleanup;
    }
    runtime_error = cudaStreamDestroy(explicit_stream);
    explicit_stream = NULL;
    if (runtime_error != cudaSuccess) {
        report_cuda(runtime_error, "cudaStreamDestroy");
        failed = 1;
        goto cleanup;
    }
    runtime_error = cudaStreamCreateWithFlags(&explicit_stream,
                                              cudaStreamNonBlocking);
    if (runtime_error == cudaSuccess)
        runtime_error = cudaStreamGetId(explicit_stream, &recreated_id);
    if (runtime_error != cudaSuccess || recreated_id == explicit_id) {
        report_cuda(runtime_error, "recreated stream ID query");
        failed = 1;
        goto cleanup;
    }
    (void)cudaStreamDestroy(explicit_stream);
    explicit_stream = NULL;

    if (cuInit(0) != CUDA_SUCCESS ||
        cuDeviceGet(&driver_device, current_device) != CUDA_SUCCESS ||
        cuCtxGetCurrent(&primary) != CUDA_SUCCESS || !primary) {
        fputs("could not query the Runtime primary context through Driver API\n",
              stderr);
        failed = 1;
        goto cleanup;
    }
    CUresult driver_result = cuStreamGetId(CU_STREAM_PER_THREAD,
                                           &driver_primary_ptds_id);
    if (driver_result != CUDA_SUCCESS) {
        report_driver(driver_result, "Driver primary PTDS ID query");
        failed = 1;
        goto cleanup;
    }
    driver_result = cuCtxCreate_v2(&explicit_context, 0, driver_device);
    if (driver_result != CUDA_SUCCESS) {
        report_driver(driver_result, "cuCtxCreate_v2");
        failed = 1;
        goto cleanup;
    }
    if (!explicit_context || cuStreamGetId(CU_STREAM_PER_THREAD,
                                           &driver_explicit_ptds_id) !=
                                 CUDA_SUCCESS) {
        fputs("could not query explicit-context PTDS ID\n", stderr);
        failed = 1;
        goto cleanup;
    }
    if (cuCtxPopCurrent_v2(&popped) != CUDA_SUCCESS ||
        popped != explicit_context ||
        cuStreamGetId(CU_STREAM_PER_THREAD, &driver_primary_ptds_id) !=
            CUDA_SUCCESS) {
        fputs("could not restore primary context after explicit-context query\n",
              stderr);
        failed = 1;
        goto cleanup;
    }
    if (driver_primary_ptds_id != runtime_ptds_id ||
        driver_explicit_ptds_id == driver_primary_ptds_id) {
        fputs("PTDS identity did not follow the host-thread/context pair\n",
              stderr);
        failed = 1;
        goto cleanup;
    }
    if (cuStreamGetDevice(CU_STREAM_PER_THREAD, &driver_device) != CUDA_SUCCESS ||
        driver_device != current_device) {
        fputs("Driver PTDS device query did not return the owning device\n",
              stderr);
        failed = 1;
        goto cleanup;
    }
    if (cuCtxDestroy_v2(explicit_context) != CUDA_SUCCESS) {
        fputs("could not destroy first explicit context\n", stderr);
        failed = 1;
        goto cleanup;
    }
    explicit_context = NULL;
    if (cuCtxCreate_v2(&explicit_context, 0, driver_device) != CUDA_SUCCESS ||
        cuStreamGetId(CU_STREAM_PER_THREAD, &fresh_explicit_ptds_id) !=
            CUDA_SUCCESS || fresh_explicit_ptds_id == driver_explicit_ptds_id) {
        fputs("recreated context reused a PTDS ID\n", stderr);
        failed = 1;
        goto cleanup;
    }
    if (cuCtxPopCurrent_v2(&popped) != CUDA_SUCCESS ||
        popped != explicit_context || cuCtxDestroy_v2(explicit_context) !=
            CUDA_SUCCESS) {
        fputs("could not clean up recreated explicit context\n", stderr);
        failed = 1;
        goto cleanup;
    }
    explicit_context = NULL;

    for (size_t i = 0; i < 2; ++i) {
        if (pthread_create(&threads[i], NULL, query_thread_default_stream,
                           &thread_results[i]) != 0) {
            perror("pthread_create");
            failed = 1;
            goto cleanup;
        }
        thread_started[i] = true;
    }
    for (size_t i = 0; i < 2; ++i) {
        if (pthread_join(threads[i], NULL) != 0) {
            perror("pthread_join");
            failed = 1;
            goto cleanup;
        }
        thread_started[i] = false;
        if (thread_results[i].error != cudaSuccess ||
            thread_results[i].id == runtime_ptds_id ||
            thread_results[i].id == legacy_id) {
            report_cuda(thread_results[i].error, "worker PTDS query");
            failed = 1;
        }
    }
    if (thread_results[0].id == thread_results[1].id) {
        fputs("different host threads received the same PTDS ID\n", stderr);
        failed = 1;
    }

    if (!failed)
        puts("PASS: stream IDs persist, remain unique across legacy/PTDS/context/thread lifetimes, and report the owning device");

cleanup:
    for (size_t i = 0; i < 2; ++i) {
        if (thread_started[i])
            (void)pthread_join(threads[i], NULL);
    }
    if (explicit_stream)
        (void)cudaStreamDestroy(explicit_stream);
    if (explicit_context) {
        if (cuCtxGetCurrent(&popped) == CUDA_SUCCESS &&
            popped == explicit_context) {
            (void)cuCtxPopCurrent_v2(&popped);
        }
        (void)cuCtxDestroy_v2(explicit_context);
    }
    return failed ? 1 : 0;
}
