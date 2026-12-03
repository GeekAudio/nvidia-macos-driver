#include "cuda_user_object.h"

#include <limits.h>
#include <pthread.h>
#include <stdlib.h>

struct CUuserObject_st {
    void *user_data;
    CUhostFn destroy;
    uint64_t references;
    uint64_t graph_references;
    struct CUuserObject_st *next_live;
    struct CUuserObject_st *next_callback;
};

static pthread_mutex_t object_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t callback_ready = PTHREAD_COND_INITIALIZER;
static CUuserObject live_objects;
static CUuserObject callback_head;
static CUuserObject callback_tail;
static pthread_t callback_thread;
static bool callback_thread_started;

static void *run_callbacks(void *unused)
{
    (void)unused;
    for (;;) {
        pthread_mutex_lock(&object_lock);
        while (!callback_head)
            pthread_cond_wait(&callback_ready, &object_lock);
        CUuserObject object = callback_head;
        callback_head = object->next_callback;
        if (!callback_head)
            callback_tail = NULL;
        object->next_callback = NULL;
        pthread_mutex_unlock(&object_lock);

        object->destroy(object->user_data);
        free(object);
    }
    return NULL;
}

static bool ensure_callback_thread_locked(void)
{
    if (callback_thread_started)
        return true;
    if (pthread_create(&callback_thread, NULL, run_callbacks, NULL) != 0)
        return false;
    if (pthread_detach(callback_thread) != 0) {
        /* A joinable worker still safely services callbacks for this process. */
    }
    callback_thread_started = true;
    return true;
}

static CUuserObject find_object_locked(CUuserObject candidate)
{
    for (CUuserObject object = live_objects; object; object = object->next_live)
        if (object == candidate)
            return object;
    return NULL;
}

static void enqueue_destroy_locked(CUuserObject object)
{
    CUuserObject *link = &live_objects;
    while (*link && *link != object)
        link = &(*link)->next_live;
    if (*link)
        *link = object->next_live;
    object->next_live = NULL;
    if (callback_tail)
        callback_tail->next_callback = object;
    else
        callback_head = object;
    callback_tail = object;
    pthread_cond_signal(&callback_ready);
}

CUresult cuUserObjectCreate(CUuserObject *out, void *user_data,
                            CUhostFn destroy, unsigned int initial_refcount,
                            unsigned int flags)
{
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (!destroy || !initial_refcount || initial_refcount > INT_MAX ||
        flags != CU_USER_OBJECT_NO_DESTRUCTOR_SYNC)
        return CUDA_ERROR_INVALID_VALUE;

    CUuserObject object = calloc(1, sizeof(*object));
    if (!object)
        return CUDA_ERROR_OUT_OF_MEMORY;
    object->user_data = user_data;
    object->destroy = destroy;
    object->references = initial_refcount;

    pthread_mutex_lock(&object_lock);
    if (!ensure_callback_thread_locked()) {
        pthread_mutex_unlock(&object_lock);
        free(object);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    object->next_live = live_objects;
    live_objects = object;
    pthread_mutex_unlock(&object_lock);
    *out = object;
    return CUDA_SUCCESS;
}

CUresult cuUserObjectRetain(CUuserObject candidate, unsigned int count)
{
    if (!candidate || !count || count > INT_MAX)
        return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&object_lock);
    CUuserObject object = find_object_locked(candidate);
    if (!object || UINT64_MAX - object->references < count) {
        pthread_mutex_unlock(&object_lock);
        return CUDA_ERROR_INVALID_VALUE;
    }
    object->references += count;
    pthread_mutex_unlock(&object_lock);
    return CUDA_SUCCESS;
}

CUresult cuUserObjectRelease(CUuserObject candidate, unsigned int count)
{
    if (!candidate || !count || count > INT_MAX)
        return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&object_lock);
    CUuserObject object = find_object_locked(candidate);
    if (!object || object->references - object->graph_references < count) {
        pthread_mutex_unlock(&object_lock);
        return CUDA_ERROR_INVALID_VALUE;
    }
    object->references -= count;
    if (!object->references)
        enqueue_destroy_locked(object);
    pthread_mutex_unlock(&object_lock);
    return CUDA_SUCCESS;
}

CUresult nvk_user_object_graph_retain(CUuserObject candidate, uint64_t count,
                                      bool move_from_caller)
{
    if (!candidate || !count)
        return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&object_lock);
    CUuserObject object = find_object_locked(candidate);
    if (!object || UINT64_MAX - object->graph_references < count ||
        (!move_from_caller && UINT64_MAX - object->references < count) ||
        (move_from_caller && object->references - object->graph_references < count)) {
        pthread_mutex_unlock(&object_lock);
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (!move_from_caller)
        object->references += count;
    object->graph_references += count;
    pthread_mutex_unlock(&object_lock);
    return CUDA_SUCCESS;
}

CUresult nvk_user_object_graph_release(CUuserObject candidate, uint64_t count)
{
    if (!candidate || !count)
        return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&object_lock);
    CUuserObject object = find_object_locked(candidate);
    if (!object || object->graph_references < count || object->references < count) {
        pthread_mutex_unlock(&object_lock);
        return CUDA_ERROR_INVALID_VALUE;
    }
    object->graph_references -= count;
    object->references -= count;
    if (!object->references)
        enqueue_destroy_locked(object);
    pthread_mutex_unlock(&object_lock);
    return CUDA_SUCCESS;
}

static bool grow_refs(CudaGraphUserObjectRef **refs, size_t *capacity,
                      size_t required)
{
    if (required <= *capacity)
        return true;
    if (required > SIZE_MAX / sizeof(**refs))
        return false;
    size_t next = *capacity ? *capacity : 4;
    while (next < required) {
        if (next > SIZE_MAX / 2) {
            next = required;
            break;
        }
        next *= 2;
    }
    if (next > SIZE_MAX / sizeof(**refs))
        return false;
    CudaGraphUserObjectRef *grown = realloc(*refs, next * sizeof(**refs));
    if (!grown)
        return false;
    *refs = grown;
    *capacity = next;
    return true;
}

CUresult nvk_user_object_set_add(CudaGraphUserObjectRef **refs,
                                 size_t *count, size_t *capacity,
                                 CUuserObject object, uint64_t references,
                                 bool move_from_caller)
{
    if (!refs || !count || !capacity || !object || !references)
        return CUDA_ERROR_INVALID_VALUE;
    size_t index = 0;
    for (; index < *count; ++index)
        if ((*refs)[index].object == object)
            break;
    const bool found = index < *count;
    if (found && UINT64_MAX - (*refs)[index].count < references)
        return CUDA_ERROR_INVALID_VALUE;
    if (!found && (*count == SIZE_MAX ||
                   !grow_refs(refs, capacity, *count + 1)))
        return CUDA_ERROR_OUT_OF_MEMORY;

    CUresult result = nvk_user_object_graph_retain(object, references,
                                                    move_from_caller);
    if (result != CUDA_SUCCESS)
        return result;
    if (found) {
        (*refs)[index].count += references;
    } else {
        (*refs)[*count] = (CudaGraphUserObjectRef){object, references};
        ++*count;
    }
    return CUDA_SUCCESS;
}

CUresult nvk_user_object_set_clone(CudaGraphUserObjectRef **out,
                                   size_t *out_count,
                                   size_t *out_capacity,
                                   const CudaGraphUserObjectRef *source,
                                   size_t source_count)
{
    if (!out || !out_count || !out_capacity || (source_count && !source))
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    *out_count = 0;
    *out_capacity = 0;
    if (!source_count)
        return CUDA_SUCCESS;
    if (source_count > SIZE_MAX / sizeof(**out))
        return CUDA_ERROR_OUT_OF_MEMORY;
    *out = calloc(source_count, sizeof(**out));
    if (!*out)
        return CUDA_ERROR_OUT_OF_MEMORY;
    *out_capacity = source_count;
    for (size_t i = 0; i < source_count; ++i) {
        CUresult result = nvk_user_object_set_add(out, out_count, out_capacity,
                                                  source[i].object,
                                                  source[i].count, false);
        if (result != CUDA_SUCCESS)
            return result;
    }
    return CUDA_SUCCESS;
}

void nvk_user_object_set_destroy(CudaGraphUserObjectRef *refs, size_t count)
{
    if (!refs)
        return;
    for (size_t i = 0; i < count; ++i)
        (void)nvk_user_object_graph_release(refs[i].object, refs[i].count);
    free(refs);
}
