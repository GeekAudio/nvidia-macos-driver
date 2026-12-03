#include "../cuda_user_object.h"

#include <pthread.h>
#include <stdio.h>
#include <time.h>

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t ready;
    bool called;
    pthread_t callback_thread;
    int value;
} CallbackProbe;

static void destroy_probe(void *data)
{
    CallbackProbe *probe = data;
    pthread_mutex_lock(&probe->lock);
    probe->called = true;
    probe->callback_thread = pthread_self();
    pthread_cond_signal(&probe->ready);
    pthread_mutex_unlock(&probe->lock);
}

static int wait_for_callback(CallbackProbe *probe)
{
    struct timespec deadline;
    if (clock_gettime(CLOCK_REALTIME, &deadline) != 0)
        return 0;
    deadline.tv_sec += 5;
    pthread_mutex_lock(&probe->lock);
    while (!probe->called) {
        int error = pthread_cond_timedwait(&probe->ready, &probe->lock,
                                           &deadline);
        if (error != 0) {
            pthread_mutex_unlock(&probe->lock);
            return 0;
        }
    }
    const bool correct_thread =
        !pthread_equal(probe->callback_thread, pthread_self());
    const bool correct_value = probe->value == 73;
    pthread_mutex_unlock(&probe->lock);
    return correct_thread && correct_value;
}

static void init_probe(CallbackProbe *probe)
{
    *probe = (CallbackProbe){.value = 73};
    pthread_mutex_init(&probe->lock, NULL);
    pthread_cond_init(&probe->ready, NULL);
}

static void destroy_probe_sync(CallbackProbe *probe)
{
    pthread_cond_destroy(&probe->ready);
    pthread_mutex_destroy(&probe->lock);
}

static bool callback_has_run(CallbackProbe *probe)
{
    pthread_mutex_lock(&probe->lock);
    const bool called = probe->called;
    pthread_mutex_unlock(&probe->lock);
    return called;
}

static int check(int condition, const char *label)
{
    if (condition)
        return 1;
    fprintf(stderr, "FAIL: %s\n", label);
    return 0;
}

int main(void)
{
    int passed = 1;
    CallbackProbe cloned;
    init_probe(&cloned);
    CUuserObject object = NULL;
    passed &= check(cuUserObjectCreate(&object, &cloned, destroy_probe, 0,
                                      CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) ==
                        CUDA_ERROR_INVALID_VALUE && object == NULL,
                    "create rejects zero initial refs and clears output");
    passed &= check(cuUserObjectCreate(&object, &cloned, destroy_probe, 1, 0) ==
                        CUDA_ERROR_INVALID_VALUE && object == NULL,
                    "create requires no-destructor-sync flag");
    passed &= check(cuUserObjectCreate(&object, &cloned, destroy_probe, 1,
                                      CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) ==
                        CUDA_SUCCESS && object != NULL,
                    "create object");

    CudaGraphUserObjectRef *source_refs = NULL;
    size_t source_count = 0, source_capacity = 0;
    CudaGraphUserObjectRef *clone_refs = NULL;
    size_t clone_count = 0, clone_capacity = 0;
    passed &= check(nvk_user_object_set_add(&source_refs, &source_count,
                                            &source_capacity, object, 2, false) ==
                        CUDA_SUCCESS,
                    "graph retains two refs");
    passed &= check(cuUserObjectRelease(object, 2) == CUDA_ERROR_INVALID_VALUE,
                    "caller cannot release refs owned by graphs");
    passed &= check(cuUserObjectRelease(object, 0) == CUDA_ERROR_INVALID_VALUE,
                    "release rejects zero count");
    passed &= check(nvk_user_object_set_clone(&clone_refs, &clone_count,
                                              &clone_capacity, source_refs,
                                              source_count) == CUDA_SUCCESS &&
                        clone_count == 1 && clone_refs[0].count == 2,
                    "clone preserves association multiplicity");
    passed &= check(nvk_user_object_graph_release(object, 5) ==
                        CUDA_ERROR_INVALID_VALUE,
                    "graph release rejects total-ref underflow without changes");
    passed &= check(cuUserObjectRelease(object, 1) == CUDA_SUCCESS,
                    "caller releases its own initial ref");
    nvk_user_object_set_destroy(source_refs, source_count);
    passed &= check(!callback_has_run(&cloned),
                    "clone still owns refs after source cleanup");
    nvk_user_object_set_destroy(clone_refs, clone_count);
    passed &= check(wait_for_callback(&cloned),
                    "last graph release invokes callback asynchronously");
    destroy_probe_sync(&cloned);

    CallbackProbe moved;
    init_probe(&moved);
    object = NULL;
    passed &= check(cuUserObjectCreate(&object, &moved, destroy_probe, 1,
                                      CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) ==
                        CUDA_SUCCESS,
                    "create object for moved ownership");
    source_refs = NULL;
    source_count = source_capacity = 0;
    clone_refs = NULL;
    clone_count = clone_capacity = 0;
    passed &= check(nvk_user_object_set_add(&source_refs, &source_count,
                                            &source_capacity, object, 1, true) ==
                        CUDA_SUCCESS,
                    "move caller ref into graph");
    passed &= check(cuUserObjectRelease(object, 1) == CUDA_ERROR_INVALID_VALUE,
                    "moved caller ref cannot be released again");
    passed &= check(nvk_user_object_set_clone(&clone_refs, &clone_count,
                                              &clone_capacity, source_refs,
                                              source_count) == CUDA_SUCCESS,
                    "clone moved graph ref");
    nvk_user_object_set_destroy(source_refs, source_count);
    passed &= check(!callback_has_run(&moved), "cloned moved ref remains live");
    nvk_user_object_set_destroy(clone_refs, clone_count);
    passed &= check(wait_for_callback(&moved),
                    "moved ref callback follows final clone release");
    destroy_probe_sync(&moved);

    CallbackProbe rollback;
    init_probe(&rollback);
    object = NULL;
    passed &= check(cuUserObjectCreate(&object, &rollback, destroy_probe, 1,
                                      CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) ==
                        CUDA_SUCCESS,
                    "create object for clone rollback");
    source_refs = NULL;
    source_count = source_capacity = 0;
    passed &= check(nvk_user_object_set_add(&source_refs, &source_count,
                                            &source_capacity, object, 1, false) ==
                        CUDA_SUCCESS,
                    "prepare clone rollback source");
    CudaGraphUserObjectRef invalid_source[] = {
        source_refs[0], {(CUuserObject)(uintptr_t)1, 1}
    };
    clone_refs = NULL;
    clone_count = clone_capacity = 0;
    passed &= check(nvk_user_object_set_clone(&clone_refs, &clone_count,
                                              &clone_capacity, invalid_source, 2) ==
                        CUDA_ERROR_INVALID_VALUE && clone_count == 1,
                    "failed clone reports error after partial retain");
    nvk_user_object_set_destroy(clone_refs, clone_count);
    passed &= check(cuUserObjectRelease(object, 1) == CUDA_SUCCESS,
                    "caller releases after failed clone rollback");
    nvk_user_object_set_destroy(source_refs, source_count);
    passed &= check(wait_for_callback(&rollback),
                    "failed clone drops its partial reference");
    destroy_probe_sync(&rollback);

    if (!passed)
        return 1;
    puts("PASS CUDA user-object refs, move, clone, rollback and async destruction");
    return 0;
}
