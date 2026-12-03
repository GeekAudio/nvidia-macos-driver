#include <cuda_runtime_api.h>

#include <pthread.h>
#include <stdio.h>
#include <time.h>

_Static_assert(CUDART_VERSION == 12090, "official CUDA Runtime header version");
_Static_assert(cudaUserObjectNoDestructorSync == 0x1,
               "official CUDA user-object flag ABI");
_Static_assert(cudaGraphUserObjectMove == 0x1,
               "official CUDA graph user-object flag ABI");
_Static_assert(sizeof(cudaUserObject_t) == sizeof(void *),
               "CUDA Runtime user-object handle ABI");
_Static_assert(sizeof(cudaGraph_t) == sizeof(void *),
               "CUDA Runtime graph handle ABI");

typedef cudaError_t (CUDARTAPI *UserObjectCreateFn)(
    cudaUserObject_t *, void *, cudaHostFn_t, unsigned int, unsigned int);
typedef cudaError_t (CUDARTAPI *UserObjectRefFn)(cudaUserObject_t, unsigned int);
typedef cudaError_t (CUDARTAPI *GraphRetainUserObjectFn)(
    cudaGraph_t, cudaUserObject_t, unsigned int, unsigned int);
typedef cudaError_t (CUDARTAPI *GraphReleaseUserObjectFn)(
    cudaGraph_t, cudaUserObject_t, unsigned int);

static UserObjectCreateFn runtime_create = &cudaUserObjectCreate;
static UserObjectRefFn runtime_retain = &cudaUserObjectRetain;
static UserObjectRefFn runtime_release = &cudaUserObjectRelease;
static GraphRetainUserObjectFn runtime_graph_retain = &cudaGraphRetainUserObject;
static GraphReleaseUserObjectFn runtime_graph_release = &cudaGraphReleaseUserObject;

typedef struct CallbackState {
    pthread_mutex_t lock;
    pthread_cond_t done;
    int called;
} CallbackState;

static void destroy_user_object(void *data)
{
    CallbackState *state = data;
    pthread_mutex_lock(&state->lock);
    state->called = 1;
    pthread_cond_signal(&state->done);
    pthread_mutex_unlock(&state->lock);
}

static int wait_for_destroy(CallbackState *state)
{
    struct timespec deadline;
    if (clock_gettime(CLOCK_REALTIME, &deadline) != 0)
        return 0;
    deadline.tv_sec += 5;
    pthread_mutex_lock(&state->lock);
    while (!state->called) {
        if (pthread_cond_timedwait(&state->done, &state->lock, &deadline) != 0) {
            pthread_mutex_unlock(&state->lock);
            return 0;
        }
    }
    pthread_mutex_unlock(&state->lock);
    return 1;
}

/* Keep both graph symbols linked through the official 12.9 prototypes without
 * invoking graph operations, which require a CUDA context. */
cudaError_t cuda_user_object_graph_abi_link_probe(
    cudaGraph_t graph, cudaUserObject_t object)
{
    cudaError_t result = runtime_graph_retain(graph, object, 1, 0);
    return result == cudaSuccess
               ? runtime_graph_release(graph, object, 1)
               : result;
}

int main(void)
{
    int version = 0;
    if (cudaRuntimeGetVersion(&version) != cudaSuccess ||
        version != CUDART_VERSION) {
        fprintf(stderr, "FAIL Runtime version does not match official CUDA 12.9 headers\n");
        return 1;
    }

    CallbackState state = {0};
    pthread_mutex_init(&state.lock, NULL);
    pthread_cond_init(&state.done, NULL);

    cudaUserObject_t object = NULL;
    if (runtime_create(&object, &state, destroy_user_object, 0,
                       cudaUserObjectNoDestructorSync) != cudaErrorInvalidValue ||
        object != NULL || cudaPeekAtLastError() != cudaErrorInvalidValue ||
        cudaGetLastError() != cudaErrorInvalidValue) {
        fprintf(stderr, "FAIL Runtime invalid-value mapping and last-error state\n");
        return 1;
    }

    if (runtime_create(&object, &state, destroy_user_object, 1,
                       cudaUserObjectNoDestructorSync) != cudaSuccess ||
        runtime_retain(object, 1) != cudaSuccess ||
        runtime_release(object, 2) != cudaSuccess ||
        !wait_for_destroy(&state)) {
        fprintf(stderr, "FAIL Runtime user-object lifetime through official ABI\n");
        return 1;
    }

    pthread_cond_destroy(&state.done);
    pthread_mutex_destroy(&state.lock);
    puts("PASS official CUDA 12.9 Runtime header ABI, version, error mapping and user-object lifetime");
    return 0;
}
