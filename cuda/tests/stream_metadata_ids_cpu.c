#include "../stream_metadata_ids.h"
#include "../context_thread_state.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

enum { WORKERS = 8, IDS_PER_WORKER = 4000 };

struct fixture {
    atomic_ullong next_id;
    unsigned long long worker_ptds[WORKERS][2];
    unsigned long long worker_ids[WORKERS][IDS_PER_WORKER];
};

struct worker_arg {
    struct fixture *fixture;
    unsigned int index;
};

static void *allocate_worker_ids(void *opaque)
{
    struct worker_arg *arg = opaque;
    struct fixture *fixture = arg->fixture;
    unsigned int index = arg->index;
    const uintptr_t context_tokens[2] = { 0xabc, 0xdef };
    for (size_t context = 0; context < 2; ++context) {
        uint64_t id = 0;
        uint64_t repeated = 0;
        unsigned long long candidate = 0;
        if (cuda_thread_context_ptds_get_stream_id(context_tokens[context], &id) !=
                CUDA_THREAD_STATE_SUCCESS || id != 0 ||
            !nvk_stream_id_allocate(&fixture->next_id, &candidate) ||
            cuda_thread_context_ptds_set_stream_id(context_tokens[context],
                                                   candidate, &id) !=
                CUDA_THREAD_STATE_SUCCESS ||
            cuda_thread_context_ptds_get_stream_id(context_tokens[context],
                                                   &repeated) !=
                CUDA_THREAD_STATE_SUCCESS || repeated != id)
            return (void *)1;
        fixture->worker_ptds[index][context] = id;
    }

    for (size_t i = 0; i < IDS_PER_WORKER; ++i) {
        if (!nvk_stream_id_allocate(&fixture->next_id,
                                    &fixture->worker_ids[index][i]))
            return (void *)1;
    }
    return NULL;
}

static int compare_ids(const void *left, const void *right)
{
    unsigned long long a = *(const unsigned long long *)left;
    unsigned long long b = *(const unsigned long long *)right;
    return (a > b) - (a < b);
}

int main(void)
{
    struct fixture fixture = { .next_id = ATOMIC_VAR_INIT(1),
                               .worker_ptds = {{0}} };
    unsigned long long legacy_context_a = 0;
    unsigned long long legacy_context_b = 0;
    unsigned long long legacy_again = 0;
    unsigned long long legacy_again_a = 0;
    uint64_t main_ptds_context_a = 0;
    uint64_t main_ptds_context_b = 0;
    uint64_t main_ptds_again = 0;
    unsigned long long main_explicit = 0;
    unsigned long long main_ptds_candidate = 0;
    uint64_t main_ptds_stored = 0;
    const uintptr_t context_a = 0xabc;
    const uintptr_t context_b = 0xdef;

    if (!nvk_stream_id_get_cached(&fixture.next_id, &legacy_context_a,
                                  &legacy_again) ||
        !nvk_stream_id_get_cached(&fixture.next_id, &legacy_context_a,
                                  &legacy_again_a) ||
        !nvk_stream_id_get_cached(&fixture.next_id, &legacy_context_b,
                                  &legacy_context_b) ||
        legacy_again != legacy_again_a || legacy_again == legacy_context_b ||
        cuda_thread_context_ptds_set_stream_id(context_a, 0, NULL) !=
            CUDA_THREAD_STATE_UNKNOWN ||
        !nvk_stream_id_allocate(&fixture.next_id, &main_ptds_candidate) ||
        cuda_thread_context_ptds_set_stream_id(context_a, main_ptds_candidate,
                                               &main_ptds_stored) !=
            CUDA_THREAD_STATE_SUCCESS) {
        fputs("initial ID allocation failed\n", stderr);
        return 1;
    }
    main_ptds_context_a = main_ptds_stored;

    if (!nvk_stream_id_allocate(&fixture.next_id, &main_ptds_candidate) ||
        cuda_thread_context_ptds_set_stream_id(context_b, main_ptds_candidate,
                                               &main_ptds_stored) !=
            CUDA_THREAD_STATE_SUCCESS) {
        fputs("per-context PTDS ID allocation failed\n", stderr);
        return 1;
    }
    main_ptds_context_b = main_ptds_stored;
    if (cuda_thread_context_ptds_get_stream_id(context_a, &main_ptds_again) !=
            CUDA_THREAD_STATE_SUCCESS || main_ptds_again != main_ptds_context_a ||
        main_ptds_context_a == main_ptds_context_b ||
        !nvk_stream_id_allocate(&fixture.next_id, &main_explicit)) {
        fputs("PTDS identity validation failed\n", stderr);
        return 1;
    }

    pthread_t threads[WORKERS];
    struct worker_arg args[WORKERS];
    for (unsigned int i = 0; i < WORKERS; ++i) {
        args[i] = (struct worker_arg){ .fixture = &fixture, .index = i };
        if (pthread_create(&threads[i], NULL, allocate_worker_ids, &args[i]) != 0) {
            fputs("pthread_create failed\n", stderr);
            return 1;
        }
    }
    for (unsigned int i = 0; i < WORKERS; ++i) {
        void *status = NULL;
        if (pthread_join(threads[i], &status) != 0 || status != NULL) {
            fputs("worker ID allocation failed\n", stderr);
            return 1;
        }
    }

    const size_t count = 5 + WORKERS * (2 + IDS_PER_WORKER);
    unsigned long long *ids = calloc(count, sizeof(*ids));
    if (!ids)
        return 1;
    size_t at = 0;
    ids[at++] = legacy_context_a;
    ids[at++] = legacy_context_b;
    ids[at++] = main_ptds_context_a;
    ids[at++] = main_ptds_context_b;
    ids[at++] = main_explicit;
    for (unsigned int i = 0; i < WORKERS; ++i) {
        ids[at++] = fixture.worker_ptds[i][0];
        ids[at++] = fixture.worker_ptds[i][1];
        for (size_t j = 0; j < IDS_PER_WORKER; ++j)
            ids[at++] = fixture.worker_ids[i][j];
    }
    qsort(ids, at, sizeof(*ids), compare_ids);
    for (size_t i = 1; i < at; ++i) {
        if (ids[i - 1] == ids[i]) {
            fputs("stream IDs are not unique\n", stderr);
            free(ids);
            return 1;
        }
    }
    free(ids);

    atomic_ullong exhausted = ATOMIC_VAR_INIT(UINT64_MAX);
    unsigned long long untouched = 0xfeedULL;
    if (nvk_stream_id_allocate(&exhausted, &untouched) ||
        untouched != 0xfeedULL) {
        fputs("ID exhaustion did not fail without modifying output\n", stderr);
        return 1;
    }

    if (cuda_thread_context_ptds_invalidate(context_a) !=
        CUDA_THREAD_STATE_SUCCESS ||
        cuda_thread_context_ptds_get_stream_id(context_a, &main_ptds_again) !=
            CUDA_THREAD_STATE_SUCCESS || main_ptds_again != 0) {
        fputs("context invalidation retained a PTDS stream ID\n", stderr);
        return 1;
    }

    printf("PASS: %zu unique explicit, legacy-context, and per-thread-per-context IDs; overflow rejected\n",
           at);
    return 0;
}
