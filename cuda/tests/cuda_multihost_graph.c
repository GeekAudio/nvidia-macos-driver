#include <cuda.h>
#include <cuda_runtime_api.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <time.h>

enum { output_size = 64 };

#define CHECK(call, expected) do { \
    int status = (int)(call); \
    if (status != (int)(expected)) { \
        fprintf(stderr, "%s returned %d, expected %d\n", #call, status, (int)(expected)); \
        return false; \
    } \
} while (0)
#define RT(call) CHECK(call, cudaSuccess)

struct Capture {
    atomic_uint *begun;
    void *output;
    unsigned char pattern;
    cudaGraph_t graph;
    bool passed;
};

static bool wait_for_both(const atomic_uint *count)
{
    const struct timespec delay = {.tv_nsec = 1000000};
    for (unsigned int attempt = 0; attempt < 5000; ++attempt) {
        if (atomic_load_explicit(count, memory_order_acquire) == 2)
            return true;
        nanosleep(&delay, NULL);
    }
    return false;
}

static bool capture_default_stream(struct Capture *capture)
{
    cudaError_t result = cudaSetDevice(0);
    if (result == cudaSuccess)
        result = cudaStreamBeginCapture(cudaStreamPerThread,
                                        cudaStreamCaptureModeThreadLocal);
    atomic_fetch_add_explicit(capture->begun, 1, memory_order_release);
    CHECK(result, cudaSuccess);
    if (!wait_for_both(capture->begun)) {
        fputs("Timed out waiting for the two per-thread captures\n", stderr);
        return false;
    }
    RT(cudaMemsetAsync(capture->output, capture->pattern, output_size,
                       cudaStreamPerThread));
    RT(cudaStreamEndCapture(cudaStreamPerThread, &capture->graph));
    return true;
}

static void *capture_worker(void *opaque)
{
    struct Capture *capture = opaque;
    capture->passed = capture_default_stream(capture);
    return NULL;
}

static bool replay_and_check(const struct Capture *capture, cudaStream_t stream)
{
    cudaGraphExec_t exec = NULL;
    size_t nodes = 0;
    unsigned char output[output_size];
    RT(cudaGraphGetNodes(capture->graph, NULL, &nodes));
    if (nodes != 1) {
        fprintf(stderr, "Expected one fill per capture, got %zu nodes\n", nodes);
        return false;
    }
    RT(cudaGraphInstantiateWithFlags(&exec, capture->graph, 0));
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(output, capture->output, sizeof(output), cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < sizeof(output); ++index) {
        if (output[index] != capture->pattern) {
            fprintf(stderr, "Graph replay mismatch at byte %zu\n", index);
            return false;
        }
    }
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(capture->graph));
    RT(cudaFree(capture->output));
    return true;
}

struct EndCapture {
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaError_t status;
};

static void *end_capture_worker(void *opaque)
{
    struct EndCapture *work = opaque;
    work->status = cudaSetDevice(0);
    if (work->status == cudaSuccess)
        work->status = cudaStreamEndCapture(work->stream, &work->graph);
    return NULL;
}

static bool check_end_thread(cudaStream_t stream, enum cudaStreamCaptureMode mode,
                             cudaError_t expected)
{
    RT(cudaStreamBeginCapture(stream, mode));
    struct EndCapture work = {.stream = stream};
    pthread_t thread;
    if (pthread_create(&thread, NULL, end_capture_worker, &work) != 0 ||
        pthread_join(thread, NULL) != 0)
        return false;

    CHECK(work.status, expected);
    if (expected == cudaErrorStreamCaptureWrongThread) {
        if (work.graph != NULL)
            return false;
        RT(cudaStreamEndCapture(stream, &work.graph));
    }
    RT(cudaGraphDestroy(work.graph));
    return true;
}

static bool check_multihost_capture(void)
{
    RT(cudaSetDevice(0));
    cudaStream_t stream = NULL;
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    atomic_uint begun = 0;
    struct Capture captures[] = {
        {.begun = &begun, .pattern = 0x3c},
        {.begun = &begun, .pattern = 0xa7},
    };
    pthread_t worker;
    for (size_t index = 0; index < 2; ++index)
        RT(cudaMalloc(&captures[index].output, output_size));
    if (pthread_create(&worker, NULL, capture_worker, &captures[1]) != 0)
        return false;
    (void)capture_worker(&captures[0]);
    if (pthread_join(worker, NULL) != 0)
        return false;
    if (!captures[0].passed || !captures[1].passed ||
        captures[0].graph == captures[1].graph) {
        fputs("The two per-thread streams did not produce distinct graphs\n", stderr);
        return false;
    }
    for (size_t index = 0; index < 2; ++index) {
        if (!replay_and_check(&captures[index], stream))
            return false;
    }
    if (!check_end_thread(stream, cudaStreamCaptureModeThreadLocal,
                          cudaErrorStreamCaptureWrongThread) ||
        !check_end_thread(stream, cudaStreamCaptureModeRelaxed, cudaSuccess))
        return false;
    RT(cudaStreamDestroy(stream));
    return true;
}

int main(void)
{
    _Static_assert(CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD == 908,
                   "CUDA Driver wrong-thread capture ABI");
    _Static_assert(cudaErrorStreamCaptureWrongThread == 908,
                   "CUDA Runtime wrong-thread capture ABI");
    if (!check_multihost_capture())
        return 1;
    puts("PASS CUDA concurrent per-thread graph capture, 128 GPU bytes, and capture thread rules");
    return 0;
}
