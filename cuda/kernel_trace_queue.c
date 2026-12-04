#include "kernel_trace_queue.h"

#include <pthread.h>
#include <string.h>

static pthread_mutex_t queue_lock = PTHREAD_MUTEX_INITIALIZER;
static struct CudaVkKernelTraceRecord records[NVK_KERNEL_TRACE_QUEUE_CAPACITY];
static size_t record_count;
static size_t outstanding_count;
static uint64_t dropped_count;

static void
note_drop_locked(void)
{
    if (dropped_count != UINT64_MAX)
        dropped_count++;
}

void
nvk_kernel_trace_queue_note_drop(void)
{
    pthread_mutex_lock(&queue_lock);
    note_drop_locked();
    pthread_mutex_unlock(&queue_lock);
}

int
nvk_kernel_trace_queue_reserve(void)
{
    pthread_mutex_lock(&queue_lock);
    if (outstanding_count == NVK_KERNEL_TRACE_QUEUE_CAPACITY) {
        note_drop_locked();
        pthread_mutex_unlock(&queue_lock);
        return -1;
    }
    outstanding_count++;
    pthread_mutex_unlock(&queue_lock);
    return 0;
}

void
nvk_kernel_trace_queue_release_reservation(void)
{
    pthread_mutex_lock(&queue_lock);
    if (outstanding_count > record_count)
        outstanding_count--;
    pthread_mutex_unlock(&queue_lock);
}

static int
queue_push(struct CudaVkKernelTraceRecord *record, int reserved)
{
    if (!record || !record->name)
        return -1;

    pthread_mutex_lock(&queue_lock);
    if ((!reserved && outstanding_count == NVK_KERNEL_TRACE_QUEUE_CAPACITY) ||
        (reserved && outstanding_count <= record_count) ||
        record_count == NVK_KERNEL_TRACE_QUEUE_CAPACITY) {
        note_drop_locked();
        pthread_mutex_unlock(&queue_lock);
        return -1;
    }
    if (!reserved)
        outstanding_count++;
    records[record_count++] = *record;
    memset(record, 0, sizeof(*record));
    pthread_mutex_unlock(&queue_lock);
    return 0;
}

int
nvk_kernel_trace_queue_push(struct CudaVkKernelTraceRecord *record)
{
    return queue_push(record, 0);
}

int
nvk_kernel_trace_queue_push_reserved(
    struct CudaVkKernelTraceRecord *record)
{
    return queue_push(record, 1);
}

int
nvk_kernel_trace_queue_pop(uint64_t context_id,
                           struct CudaVkKernelTraceRecord *record)
{
    if (!record)
        return 0;

    pthread_mutex_lock(&queue_lock);
    size_t index = 0;
    while (index < record_count && context_id != 0 &&
           records[index].context_id != context_id)
        index++;
    if (index == record_count) {
        pthread_mutex_unlock(&queue_lock);
        return 0;
    }

    *record = records[index];
    if (index + 1 < record_count)
        memmove(&records[index], &records[index + 1],
                (record_count - index - 1) * sizeof(records[0]));
    record_count--;
    if (outstanding_count > 0)
        outstanding_count--;
    memset(&records[record_count], 0, sizeof(records[0]));
    pthread_mutex_unlock(&queue_lock);
    return 1;
}

uint64_t
nvk_kernel_trace_queue_dropped(void)
{
    pthread_mutex_lock(&queue_lock);
    uint64_t result = dropped_count;
    pthread_mutex_unlock(&queue_lock);
    return result;
}

size_t
nvk_kernel_trace_queue_count(void)
{
    pthread_mutex_lock(&queue_lock);
    size_t result = record_count;
    pthread_mutex_unlock(&queue_lock);
    return result;
}
