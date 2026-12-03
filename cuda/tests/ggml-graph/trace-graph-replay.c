#include <cuda_runtime_api.h>

#include <stdatomic.h>
#include <stdio.h>

typedef struct {
    atomic_uint calls, successes;
} Count;

static Count begin, end, instantiate, update, launch;

static cudaError_t count(Count *tally, cudaError_t status)
{
    atomic_fetch_add_explicit(&tally->calls, 1u, memory_order_relaxed);
    if (status == cudaSuccess)
        atomic_fetch_add_explicit(&tally->successes, 1u, memory_order_relaxed);
    return status;
}

static cudaError_t traced_begin(cudaStream_t stream, enum cudaStreamCaptureMode mode)
{
    return count(&begin, cudaStreamBeginCapture(stream, mode));
}

static cudaError_t traced_end(cudaStream_t stream, cudaGraph_t *graph)
{
    return count(&end, cudaStreamEndCapture(stream, graph));
}

static cudaError_t traced_instantiate(cudaGraphExec_t *exec, cudaGraph_t graph, unsigned long long flags)
{
    return count(&instantiate, cudaGraphInstantiate(exec, graph, flags));
}

static cudaError_t traced_update(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo *info)
{
    return count(&update, cudaGraphExecUpdate(exec, graph, info));
}

static cudaError_t traced_launch(cudaGraphExec_t exec, cudaStream_t stream)
{
    return count(&launch, cudaGraphLaunch(exec, stream));
}

#define INTERPOSE(replacement, original) \
    __attribute__((used, section("__DATA,__interpose"))) \
    static const struct { const void *run, *target; } mapping_##original = { \
        (const void *)&replacement, (const void *)&original \
    }

INTERPOSE(traced_begin, cudaStreamBeginCapture);
INTERPOSE(traced_end, cudaStreamEndCapture);
INTERPOSE(traced_instantiate, cudaGraphInstantiate);
INTERPOSE(traced_update, cudaGraphExecUpdate);
INTERPOSE(traced_launch, cudaGraphLaunch);

__attribute__((destructor)) static void print_trace(void)
{
    fprintf(stderr,
            "CUDA GRAPH TRACE begin=%u/%u end=%u/%u instantiate=%u/%u update=%u/%u launch=%u/%u\n",
            atomic_load(&begin.successes), atomic_load(&begin.calls),
            atomic_load(&end.successes), atomic_load(&end.calls),
            atomic_load(&instantiate.successes), atomic_load(&instantiate.calls),
            atomic_load(&update.successes), atomic_load(&update.calls),
            atomic_load(&launch.successes), atomic_load(&launch.calls));
}
