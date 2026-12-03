#include "context_local_storage.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*ContextDestroyCallback)(CUcontext, void *, void *);
typedef struct ContextLocalStorageTable {
    CUresult (*put)(CUcontext, void *, void *, ContextDestroyCallback);
    CUresult (*delete_value)(CUcontext, void *);
    CUresult (*get)(void **, CUcontext, void *);
    void *reserved;
} ContextLocalStorageTable;

typedef struct FakeContext {
    CUcontext handle;
    unsigned long long id;
    int live;
} FakeContext;

static FakeContext g_contexts[3];
static CUcontext g_current_context;
static const ContextLocalStorageTable *g_table;
static int g_callback_count;
static int g_callback_mismatch;
static CUcontext g_expected_callback_context;
static void *g_expected_callback_key;
static void *g_expected_callback_value;
static void *g_reentrant_value;
static void *g_other_context_key;
static void *g_other_context_value;
static CUcontext g_other_context;
static CUresult g_callback_get_result;
static CUresult g_callback_get_other_result;
static CUresult g_callback_put_same_result;
static CUresult g_callback_delete_same_result;
static CUresult g_callback_put_other_result;
static pthread_mutex_t g_callback_gate_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_callback_gate = PTHREAD_COND_INITIALIZER;
static int g_pause_callback;
static int g_callback_entered;
static int g_continue_callback;

static void fail(const char *message)
{
    fprintf(stderr, "FAIL context-local-storage CPU test: %s\n", message);
    exit(EXIT_FAILURE);
}

#define CHECK(condition, message) do { if (!(condition)) fail(message); } while (0)

CUresult cuCtxGetCurrent(CUcontext *context)
{
    if (!context)
        return CUDA_ERROR_INVALID_VALUE;
    *context = g_current_context;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetId(CUcontext context, unsigned long long *id)
{
    if (!id)
        return CUDA_ERROR_INVALID_VALUE;
    for (size_t index = 0; index < sizeof(g_contexts) / sizeof(g_contexts[0]); ++index) {
        if (g_contexts[index].live && g_contexts[index].handle == context) {
            *id = g_contexts[index].id;
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_INVALID_CONTEXT;
}

static void on_context_destroy(CUcontext context, void *key, void *value)
{
    ++g_callback_count;
    if (context != g_expected_callback_context || key != g_expected_callback_key ||
        value != g_expected_callback_value)
        g_callback_mismatch = 1;

    g_reentrant_value = NULL;
    g_callback_get_result = g_table->get(&g_reentrant_value, context, key);
    g_callback_get_other_result = g_table->get(
        &g_reentrant_value, NULL, g_other_context_key);
    g_callback_put_same_result = g_table->put(
        NULL, g_other_context_key, (void *)(uintptr_t)0xdead, NULL);
    g_callback_delete_same_result = g_table->delete_value(
        NULL, g_other_context_key);
    g_callback_put_other_result = g_table->put(
        g_other_context, g_other_context_key, g_other_context_value, NULL);

    pthread_mutex_lock(&g_callback_gate_lock);
    if (g_pause_callback) {
        g_callback_entered = 1;
        pthread_cond_broadcast(&g_callback_gate);
        while (!g_continue_callback)
            pthread_cond_wait(&g_callback_gate, &g_callback_gate_lock);
    }
    pthread_mutex_unlock(&g_callback_gate_lock);
}

static void *destroy_context_thread(void *context)
{
    nvkCudaContextLocalStorageDestroyContext((CUcontext)context);
    return NULL;
}

int main(void)
{
    const CUuuid cls_uuid = {{
        (char)0xc6, (char)0x93, (char)0x33, (char)0x6e,
        (char)0x11, (char)0x21, (char)0xdf, (char)0x11,
        (char)0xa8, (char)0xc3, (char)0x68, (char)0xf3,
        (char)0x55, (char)0xd8, (char)0x95, (char)0x93,
    }};
    const CUuuid unknown_uuid = {{0}};
    const void *raw_table = (const void *)(uintptr_t)1;
    CHECK(cuGetExportTable(NULL, &cls_uuid) == CUDA_ERROR_INVALID_VALUE,
          "table lookup rejects a null output pointer");
    CHECK(cuGetExportTable(&raw_table, NULL) == CUDA_ERROR_INVALID_VALUE,
          "table lookup rejects a null UUID");
    CHECK(cuGetExportTable(&raw_table, &unknown_uuid) == CUDA_ERROR_NOT_FOUND &&
          raw_table == NULL, "unknown export tables are not reported as supported");
    CHECK(cuGetExportTable(&raw_table, &cls_uuid) == CUDA_SUCCESS && raw_table,
          "v0301 table lookup succeeds");
    g_table = raw_table;
    CHECK(g_table->put && g_table->delete_value && g_table->get &&
          !g_table->reserved, "v0301 exposes put/delete/get in slots 0-2");

    CUcontext context_a = (CUcontext)(uintptr_t)0x101;
    CUcontext context_b = (CUcontext)(uintptr_t)0x202;
    CUcontext context_after_reset = context_a;
    g_contexts[0] = (FakeContext){context_a, 10, 1};
    g_contexts[1] = (FakeContext){context_b, 20, 1};
    g_contexts[2] = (FakeContext){NULL, 0, 0};
    int shared_key_storage;
    int other_key_storage;
    int callback_only_key_storage;
    int value_a_storage;
    int replacement_value_storage;
    int value_b_storage;
    int value_after_reset_storage;
    void *shared_key = &shared_key_storage;
    void *other_key = &other_key_storage;
    void *callback_only_key = &callback_only_key_storage;
    void *value_a = &value_a_storage;
    void *replacement_value = &replacement_value_storage;
    void *value_b = &value_b_storage;
    void *value_after_reset = &value_after_reset_storage;
    void *value = (void *)(uintptr_t)0xbeef;

    CHECK(g_table->get(&value, NULL, shared_key) == CUDA_ERROR_INVALID_CONTEXT &&
          value == (void *)(uintptr_t)0xbeef,
          "null context requires a current context and preserves failed output");
    g_current_context = context_a;
    CHECK(g_table->put(NULL, shared_key, value_a, on_context_destroy) == CUDA_SUCCESS,
          "null context resolves to the current context on put");
    CHECK(g_table->get(&value, NULL, shared_key) == CUDA_SUCCESS && value == value_a,
          "get resolves null context to current context");

    CHECK(g_table->put(context_b, shared_key, value_b, NULL) == CUDA_SUCCESS,
          "same key can be stored independently in a second context");
    g_current_context = context_b;
    value = NULL;
    CHECK(g_table->get(&value, NULL, shared_key) == CUDA_SUCCESS && value == value_b,
          "second context returns its own value");
    g_current_context = context_a;
    value = NULL;
    CHECK(g_table->get(&value, NULL, shared_key) == CUDA_SUCCESS && value == value_a,
          "first context remains isolated");

    CHECK(g_table->put(context_a, shared_key, replacement_value,
                       on_context_destroy) == CUDA_SUCCESS &&
          g_callback_count == 0,
          "put replaces an existing value without calling its old destructor");
    CHECK(g_table->put(context_a, other_key, value_a, NULL) == CUDA_SUCCESS &&
          g_table->put(context_a, callback_only_key, value_a, NULL) == CUDA_SUCCESS,
          "multiple keys are attached to the same context");
    CHECK(g_table->delete_value(context_b, shared_key) == CUDA_SUCCESS &&
          g_table->delete_value(context_b, shared_key) == CUDA_SUCCESS,
          "delete removes existing or missing keys without destructor calls");

    g_expected_callback_context = context_a;
    g_expected_callback_key = shared_key;
    g_expected_callback_value = replacement_value;
    g_other_context = context_b;
    g_other_context_key = other_key;
    g_other_context_value = value_b;
    g_pause_callback = 1;
    pthread_t first_destroyer;
    pthread_t second_destroyer;
    CHECK(pthread_create(&first_destroyer, NULL, destroy_context_thread,
                         context_a) == 0,
          "first concurrent teardown thread starts");
    pthread_mutex_lock(&g_callback_gate_lock);
    while (!g_callback_entered)
        pthread_cond_wait(&g_callback_gate, &g_callback_gate_lock);
    pthread_mutex_unlock(&g_callback_gate_lock);
    CHECK(pthread_create(&second_destroyer, NULL, destroy_context_thread,
                         context_a) == 0,
          "second concurrent teardown thread starts");
    CHECK(pthread_join(second_destroyer, NULL) == 0,
          "duplicate teardown returns while the first callback is active");
    pthread_mutex_lock(&g_callback_gate_lock);
    g_continue_callback = 1;
    pthread_cond_broadcast(&g_callback_gate);
    pthread_mutex_unlock(&g_callback_gate_lock);
    CHECK(pthread_join(first_destroyer, NULL) == 0,
          "first teardown finishes after the callback returns");
    g_pause_callback = 0;
    CHECK(g_callback_count == 1 && !g_callback_mismatch,
          "teardown calls each registered destructor once");
    CHECK(g_callback_get_result == CUDA_SUCCESS &&
          g_callback_get_other_result == CUDA_SUCCESS,
          "destructor can reenter get and observe the teardown snapshot");
    CHECK(g_callback_put_same_result == CUDA_ERROR_INVALID_CONTEXT &&
          g_callback_delete_same_result == CUDA_ERROR_INVALID_CONTEXT,
          "same-context mutation is rejected while destructors run");
    CHECK(g_callback_put_other_result == CUDA_SUCCESS,
          "callback may register data in a different live context");

    int before_repeat = g_callback_count;
    nvkCudaContextLocalStorageDestroyContext(context_a);
    CHECK(g_callback_count == before_repeat,
          "repeated teardown is idempotent after entries are cleared");
    g_contexts[0].live = 0;
    value = NULL;
    CHECK(g_table->get(&value, context_a, shared_key) == CUDA_ERROR_INVALID_CONTEXT,
          "destroyed handles are rejected");
    g_contexts[0] = (FakeContext){context_after_reset, 30, 1};
    CHECK(g_table->get(&value, context_after_reset, shared_key) ==
              CUDA_ERROR_INVALID_HANDLE,
          "a reset context reusing the old handle cannot see stale values");

    CHECK(g_table->put(context_after_reset, shared_key, value_after_reset,
                       on_context_destroy) == CUDA_SUCCESS,
          "replacement context can register fresh storage");
    g_expected_callback_context = context_after_reset;
    g_expected_callback_key = shared_key;
    g_expected_callback_value = value_after_reset;
    g_other_context = context_b;
    g_other_context_key = other_key;
    g_other_context_value = value_b;
    g_current_context = context_after_reset;
    nvkCudaContextLocalStorageDestroyContext(context_after_reset);
    CHECK(g_callback_count == before_repeat + 1 && !g_callback_mismatch,
          "reset callback receives the replacement context's own value");

    value = NULL;
    CHECK(g_table->get(&value, context_b, other_key) == CUDA_SUCCESS &&
          value == value_b,
          "tearing down one context preserves other contexts' entries");
    nvkCudaContextLocalStorageDestroyContext(context_b);
    puts("PASS CUDART Context Local Storage v0301 table, key isolation, callbacks, reentry, reset and teardown");
    return 0;
}
