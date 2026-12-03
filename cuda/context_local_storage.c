#include "context_local_storage.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

typedef void (*ContextDestroyCallback)(CUcontext, void *, void *);

typedef struct ContextLocalEntry {
    void *key;
    void *value;
    ContextDestroyCallback destroy;
    struct ContextLocalEntry *next;
} ContextLocalEntry;

typedef struct ContextLocalState {
    CUcontext context;
    bool destroying;
    ContextLocalEntry *entries;
    struct ContextLocalState *next;
} ContextLocalState;

/* Protect the per-context registry across concurrent CUDART table calls.
 * Destroy callbacks run after releasing this lock so they may reenter the table. */
static pthread_mutex_t g_context_local_storage_lock = PTHREAD_MUTEX_INITIALIZER;
static ContextLocalState *g_context_local_states;

typedef struct ContextLocalStorageTable {
    CUresult (*put)(CUcontext, void *, void *, ContextDestroyCallback);
    CUresult (*delete_value)(CUcontext, void *);
    CUresult (*get)(void **, CUcontext, void *);
    void *reserved;
} ContextLocalStorageTable;

_Static_assert(sizeof(ContextLocalStorageTable) == 4 * sizeof(void *),
               "CUDART Context Local Storage v0301 table ABI");

static CUresult resolve_context(CUcontext requested, CUcontext *resolved)
{
    if (!resolved)
        return CUDA_ERROR_INVALID_VALUE;
    if (!requested) {
        CUresult result = cuCtxGetCurrent(&requested);
        if (result != CUDA_SUCCESS)
            return result;
    }
    if (!requested)
        return CUDA_ERROR_INVALID_CONTEXT;

    unsigned long long context_id = 0;
    CUresult result = cuCtxGetId(requested, &context_id);
    if (result != CUDA_SUCCESS)
        return result;
    *resolved = requested;
    return CUDA_SUCCESS;
}

static ContextLocalState *find_state(CUcontext context)
{
    for (ContextLocalState *state = g_context_local_states; state;
         state = state->next) {
        if (state->context == context)
            return state;
    }
    return NULL;
}

static ContextLocalState *create_state(CUcontext context)
{
    ContextLocalState *state = calloc(1, sizeof(*state));
    if (!state)
        return NULL;
    state->context = context;
    state->next = g_context_local_states;
    g_context_local_states = state;
    return state;
}

static ContextLocalEntry **find_entry_link(ContextLocalState *state, void *key)
{
    ContextLocalEntry **link = &state->entries;
    while (*link && (*link)->key != key)
        link = &(*link)->next;
    return link;
}

static CUresult context_local_storage_put(
    CUcontext context, void *key, void *value, ContextDestroyCallback destroy)
{
    CUresult result = resolve_context(context, &context);
    if (result != CUDA_SUCCESS)
        return result;

    pthread_mutex_lock(&g_context_local_storage_lock);
    ContextLocalState *state = find_state(context);
    if (state && state->destroying) {
        pthread_mutex_unlock(&g_context_local_storage_lock);
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (!state) {
        state = create_state(context);
        if (!state) {
            pthread_mutex_unlock(&g_context_local_storage_lock);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }

    ContextLocalEntry **link = find_entry_link(state, key);
    if (*link) {
        /* Match ZLUDA's v0301 map semantics: replacing a key replaces its
         * callback/value without invoking the old callback. */
        (*link)->value = value;
        (*link)->destroy = destroy;
        pthread_mutex_unlock(&g_context_local_storage_lock);
        return CUDA_SUCCESS;
    }

    ContextLocalEntry *entry = calloc(1, sizeof(*entry));
    if (!entry) {
        pthread_mutex_unlock(&g_context_local_storage_lock);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    entry->key = key;
    entry->value = value;
    entry->destroy = destroy;
    *link = entry;
    pthread_mutex_unlock(&g_context_local_storage_lock);
    return CUDA_SUCCESS;
}

static CUresult context_local_storage_delete(CUcontext context, void *key)
{
    CUresult result = resolve_context(context, &context);
    if (result != CUDA_SUCCESS)
        return result;

    pthread_mutex_lock(&g_context_local_storage_lock);
    ContextLocalState *state = find_state(context);
    if (!state) {
        pthread_mutex_unlock(&g_context_local_storage_lock);
        return CUDA_SUCCESS;
    }
    if (state->destroying) {
        pthread_mutex_unlock(&g_context_local_storage_lock);
        return CUDA_ERROR_INVALID_CONTEXT;
    }

    ContextLocalEntry **link = find_entry_link(state, key);
    if (*link) {
        ContextLocalEntry *entry = *link;
        *link = entry->next;
        free(entry);
    }
    pthread_mutex_unlock(&g_context_local_storage_lock);
    return CUDA_SUCCESS;
}

static CUresult context_local_storage_get(void **value, CUcontext context,
                                          void *key)
{
    if (!value)
        return CUDA_ERROR_INVALID_VALUE;
    CUresult result = resolve_context(context, &context);
    if (result != CUDA_SUCCESS)
        return result;

    pthread_mutex_lock(&g_context_local_storage_lock);
    ContextLocalState *state = find_state(context);
    if (!state) {
        pthread_mutex_unlock(&g_context_local_storage_lock);
        return CUDA_ERROR_INVALID_HANDLE;
    }
    ContextLocalEntry *entry = *find_entry_link(state, key);
    if (!entry) {
        pthread_mutex_unlock(&g_context_local_storage_lock);
        return CUDA_ERROR_INVALID_HANDLE;
    }
    *value = entry->value;
    pthread_mutex_unlock(&g_context_local_storage_lock);
    return CUDA_SUCCESS;
}

static const unsigned char g_context_local_storage_uuid[16] = {
    0xc6, 0x93, 0x33, 0x6e, 0x11, 0x21, 0xdf, 0x11,
    0xa8, 0xc3, 0x68, 0xf3, 0x55, 0xd8, 0x95, 0x93,
};

static const ContextLocalStorageTable g_context_local_storage_table = {
    .put = context_local_storage_put,
    .delete_value = context_local_storage_delete,
    .get = context_local_storage_get,
    .reserved = NULL,
};

CUresult cuGetExportTable(const void **table, const CUuuid *table_uuid)
{
    if (!table || !table_uuid)
        return CUDA_ERROR_INVALID_VALUE;
    *table = NULL;
    if (memcmp(table_uuid->bytes, g_context_local_storage_uuid,
               sizeof(g_context_local_storage_uuid)) != 0)
        return CUDA_ERROR_NOT_FOUND;
    *table = &g_context_local_storage_table;
    return CUDA_SUCCESS;
}

void nvkCudaContextLocalStorageDestroyContext(CUcontext context)
{
    if (!context)
        return;
    pthread_mutex_lock(&g_context_local_storage_lock);
    ContextLocalState *state = find_state(context);
    if (!state || state->destroying) {
        pthread_mutex_unlock(&g_context_local_storage_lock);
        return;
    }

    /* Keep entries readable for callbacks, while rejecting put/delete on the
     * context being destroyed. This makes callback re-entry deterministic. */
    state->destroying = true;
    ContextLocalEntry *entries = state->entries;
    pthread_mutex_unlock(&g_context_local_storage_lock);

    for (ContextLocalEntry *entry = entries; entry;
         entry = entry->next) {
        if (entry->destroy)
            entry->destroy(context, entry->key, entry->value);
    }

    pthread_mutex_lock(&g_context_local_storage_lock);
    ContextLocalState **link = &g_context_local_states;
    while (*link && *link != state)
        link = &(*link)->next;
    if (*link)
        *link = state->next;
    while (state->entries) {
        ContextLocalEntry *entry = state->entries;
        state->entries = entry->next;
        free(entry);
    }
    free(state);
    pthread_mutex_unlock(&g_context_local_storage_lock);
}
