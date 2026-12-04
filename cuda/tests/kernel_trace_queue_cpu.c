#include "kernel_trace_queue.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { producer_count = 8, records_per_producer = 2048 };

struct producer_args {
    unsigned int producer;
};

static int
check(int condition, const char *message)
{
    if (condition)
        return 1;
    fprintf(stderr, "FAIL %s\n", message);
    return 0;
}

static struct CudaVkKernelTraceRecord
make_record(uint64_t context_id, uint32_t correlation_id, const char *name)
{
    struct CudaVkKernelTraceRecord record = {0};
    size_t length = strlen(name) + 1;
    record.name = malloc(length);
    if (!record.name)
        abort();
    memcpy(record.name, name, length);
    record.context_id = context_id;
    record.correlation_id = correlation_id;
    return record;
}

static void *
produce_records(void *opaque)
{
    const struct producer_args *args = opaque;
    char name[48];
    for (unsigned int index = 0; index < records_per_producer; ++index) {
        uint32_t id = args->producer * records_per_producer + index + 1;
        snprintf(name, sizeof(name), "p%u-%u", args->producer, index);
        struct CudaVkKernelTraceRecord record =
            make_record(args->producer + 1, id, name);
        if (nvk_kernel_trace_queue_push(&record) != 0)
            free(record.name);
    }
    return NULL;
}

static int
test_context_filter_and_teardown_ownership(void)
{
    if (!check(nvk_kernel_trace_queue_count() == 0,
               "test starts with an empty queue"))
        return 0;

    void *fake_context = malloc(1);
    if (!fake_context)
        return 0;
    struct CudaVkKernelTraceRecord teardown_record =
        make_record(77, 1, "survives-context-destroy");
    int staged = nvk_kernel_trace_queue_push(&teardown_record) == 0;
    free(fake_context);
    if (!check(staged && teardown_record.name == NULL,
               "push transfers owned name without retaining context pointer"))
        return 0;

    struct CudaVkKernelTraceRecord record = {0};
    if (!check(nvk_kernel_trace_queue_pop(0, &record) == 1 &&
                   record.context_id == 77 && record.name &&
                   strcmp(record.name, "survives-context-destroy") == 0,
               "global pop drains an owned record after context teardown")) {
        free(record.name);
        return 0;
    }
    free(record.name);

    struct CudaVkKernelTraceRecord a = make_record(11, 11, "ctx11-a");
    struct CudaVkKernelTraceRecord b = make_record(22, 22, "ctx22-b");
    struct CudaVkKernelTraceRecord c = make_record(11, 33, "ctx11-c");
    if (nvk_kernel_trace_queue_push(&a) != 0 ||
        nvk_kernel_trace_queue_push(&b) != 0 ||
        nvk_kernel_trace_queue_push(&c) != 0)
        return 0;

    if (!check(nvk_kernel_trace_queue_pop(22, &record) == 1 &&
                   record.context_id == 22 &&
                   strcmp(record.name, "ctx22-b") == 0,
               "context filter selects its earliest matching record")) {
        free(record.name);
        return 0;
    }
    free(record.name);
    if (!check(nvk_kernel_trace_queue_pop(11, &record) == 1 &&
                   record.correlation_id == 11 &&
                   strcmp(record.name, "ctx11-a") == 0,
               "filtered removal preserves FIFO order for remaining records")) {
        free(record.name);
        return 0;
    }
    free(record.name);
    if (!check(nvk_kernel_trace_queue_pop(0, &record) == 1 &&
                   record.correlation_id == 33 &&
                   strcmp(record.name, "ctx11-c") == 0,
               "global pop returns the oldest record across contexts")) {
        free(record.name);
        return 0;
    }
    free(record.name);
    return check(nvk_kernel_trace_queue_count() == 0,
                 "filtered records were removed exactly once");
}

static int
test_reserved_capacity(void)
{
    uint64_t dropped_before = nvk_kernel_trace_queue_dropped();
    for (size_t index = 0; index < NVK_KERNEL_TRACE_QUEUE_CAPACITY; ++index)
        if (nvk_kernel_trace_queue_reserve() != 0)
            return check(0, "reserve every bounded in-flight trace slot");
    if (!check(nvk_kernel_trace_queue_reserve() != 0,
               "in-flight reservations alone consume the global limit"))
        return 0;

    for (uint32_t index = 0; index < NVK_KERNEL_TRACE_QUEUE_CAPACITY; ++index) {
        char name[48];
        snprintf(name, sizeof(name), "reserved-%u", index);
        struct CudaVkKernelTraceRecord record =
            make_record(3, index + 1, name);
        if (nvk_kernel_trace_queue_push_reserved(&record) != 0) {
            free(record.name);
            return check(0, "reserved slot transfers to completed queue");
        }
    }
    if (!check(nvk_kernel_trace_queue_reserve() != 0,
               "completed and in-flight records share one process limit"))
        return 0;

    struct CudaVkKernelTraceRecord record = {0};
    size_t drained = 0;
    while (nvk_kernel_trace_queue_pop(0, &record)) {
        free(record.name);
        drained++;
    }
    if (!check(drained == NVK_KERNEL_TRACE_QUEUE_CAPACITY,
               "reserved records drain after transfer"))
        return 0;

    for (size_t index = 0; index < NVK_KERNEL_TRACE_QUEUE_CAPACITY; ++index)
        if (nvk_kernel_trace_queue_reserve() != 0)
            return check(0, "popping releases capacity for later traces");
    for (size_t index = 0; index < NVK_KERNEL_TRACE_QUEUE_CAPACITY; ++index)
        nvk_kernel_trace_queue_release_reservation();
    return check(nvk_kernel_trace_queue_dropped() == dropped_before + 2 &&
                     nvk_kernel_trace_queue_count() == 0,
                 "reservation overflow increments drops and releases cleanly");
}

static int
test_capacity_and_concurrency(void)
{
    uint64_t dropped_before = nvk_kernel_trace_queue_dropped();
    for (uint32_t index = 0; index < NVK_KERNEL_TRACE_QUEUE_CAPACITY + 17;
         ++index) {
        char name[48];
        snprintf(name, sizeof(name), "capacity-%u", index);
        struct CudaVkKernelTraceRecord record =
            make_record(1, index + 1, name);
        if (nvk_kernel_trace_queue_push(&record) != 0)
            free(record.name);
    }
    if (!check(nvk_kernel_trace_queue_count() ==
                   NVK_KERNEL_TRACE_QUEUE_CAPACITY,
               "queue never exceeds its fixed capacity") ||
        !check(nvk_kernel_trace_queue_dropped() == dropped_before + 17,
               "capacity overflow increments the drop counter once per record"))
        return 0;

    struct CudaVkKernelTraceRecord record = {0};
    size_t drained = 0;
    while (nvk_kernel_trace_queue_pop(0, &record)) {
        free(record.name);
        drained++;
    }
    if (!check(drained == NVK_KERNEL_TRACE_QUEUE_CAPACITY,
               "all retained capacity records drain"))
        return 0;

    dropped_before = nvk_kernel_trace_queue_dropped();
    pthread_t producers[producer_count];
    struct producer_args args[producer_count];
    for (unsigned int index = 0; index < producer_count; ++index) {
        args[index].producer = index;
        if (pthread_create(&producers[index], NULL, produce_records,
                           &args[index]) != 0)
            return check(0, "producer thread creation");
    }
    for (unsigned int index = 0; index < producer_count; ++index)
        if (pthread_join(producers[index], NULL) != 0)
            return check(0, "producer thread join");

    const size_t attempted = producer_count * records_per_producer;
    const size_t expected_drop = attempted - NVK_KERNEL_TRACE_QUEUE_CAPACITY;
    if (!check(nvk_kernel_trace_queue_count() ==
                   NVK_KERNEL_TRACE_QUEUE_CAPACITY,
               "concurrent producers preserve the fixed capacity") ||
        !check(nvk_kernel_trace_queue_dropped() ==
                   dropped_before + expected_drop,
               "concurrent full-queue drops are counted exactly"))
        return 0;

    unsigned char *seen = calloc(attempted, sizeof(*seen));
    if (!seen)
        return 0;
    drained = 0;
    while (nvk_kernel_trace_queue_pop(0, &record)) {
        uint32_t id = record.correlation_id;
        char expected_name[48];
        if (id == 0 || id > attempted || seen[id - 1]) {
            free(record.name);
            free(seen);
            return check(0, "concurrent records have unique valid IDs");
        }
        seen[id - 1] = 1;
        unsigned int producer = (id - 1) / records_per_producer;
        unsigned int index = (id - 1) % records_per_producer;
        snprintf(expected_name, sizeof(expected_name), "p%u-%u", producer,
                 index);
        if (!record.name || strcmp(record.name, expected_name) != 0) {
            free(record.name);
            free(seen);
            return check(0, "concurrent record names retain producer ownership");
        }
        free(record.name);
        drained++;
    }
    free(seen);
    return check(drained == NVK_KERNEL_TRACE_QUEUE_CAPACITY &&
                     nvk_kernel_trace_queue_count() == 0,
                 "concurrent queue drains with all names owned exactly once");
}

int
main(void)
{
    if (!test_context_filter_and_teardown_ownership() ||
        !test_reserved_capacity() ||
        !test_capacity_and_concurrency())
        return EXIT_FAILURE;
    puts("PASS bounded process-global trace queue: capacity, ownership, filters, teardown, and concurrent producers");
    return EXIT_SUCCESS;
}
