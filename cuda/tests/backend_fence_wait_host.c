#include "../backend.c"

#include <pthread.h>
#include <stdio.h>

struct WaitControl {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    int block;
    int entered;
    int released;
    VkResult result;
    unsigned int wait_calls;
    unsigned int status_calls;
    unsigned int destroyed_fence_count;
    uintptr_t destroyed_fences[8];
    unsigned int destroyed_command_pools;
    unsigned int destroyed_devices;
    unsigned int destroyed_instances;
};

static struct WaitControl g_control = {
    .mutex = PTHREAD_MUTEX_INITIALIZER,
    .condition = PTHREAD_COND_INITIALIZER,
    .result = VK_SUCCESS,
};

static VkResult VKAPI_CALL
fake_wait_for_fences(VkDevice device, uint32_t count, const VkFence *fences,
                     VkBool32 wait_all, uint64_t timeout)
{
    (void)device;
    (void)fences;
    (void)timeout;
    if (count != 1 || wait_all != VK_TRUE)
        return VK_ERROR_UNKNOWN;
    pthread_mutex_lock(&g_control.mutex);
    g_control.wait_calls++;
    g_control.entered = 1;
    pthread_cond_broadcast(&g_control.condition);
    while (g_control.block && !g_control.released)
        pthread_cond_wait(&g_control.condition, &g_control.mutex);
    VkResult result = g_control.result;
    pthread_mutex_unlock(&g_control.mutex);
    return result;
}

static VkResult VKAPI_CALL
fake_get_fence_status(VkDevice device, VkFence fence)
{
    (void)device;
    (void)fence;
    pthread_mutex_lock(&g_control.mutex);
    g_control.status_calls++;
    pthread_mutex_unlock(&g_control.mutex);
    return VK_SUCCESS;
}

static void VKAPI_CALL
fake_destroy_fence(VkDevice device, VkFence fence,
                   const VkAllocationCallbacks *allocator)
{
    (void)device;
    (void)allocator;
    pthread_mutex_lock(&g_control.mutex);
    if (g_control.destroyed_fence_count <
        sizeof(g_control.destroyed_fences) /
            sizeof(g_control.destroyed_fences[0])) {
        g_control.destroyed_fences[g_control.destroyed_fence_count] =
            (uintptr_t)fence;
    }
    g_control.destroyed_fence_count++;
    pthread_mutex_unlock(&g_control.mutex);
}

static void VKAPI_CALL
fake_destroy_command_pool(VkDevice device, VkCommandPool pool,
                          const VkAllocationCallbacks *allocator)
{
    (void)device;
    (void)pool;
    (void)allocator;
    g_control.destroyed_command_pools++;
}

static void VKAPI_CALL
fake_destroy_device(VkDevice device, const VkAllocationCallbacks *allocator)
{
    (void)device;
    (void)allocator;
    g_control.destroyed_devices++;
}

static void VKAPI_CALL
fake_destroy_instance(VkInstance instance,
                      const VkAllocationCallbacks *allocator)
{
    (void)instance;
    (void)allocator;
    g_control.destroyed_instances++;
}

static void
reset_control(int block, VkResult result)
{
    pthread_mutex_lock(&g_control.mutex);
    g_control.block = block;
    g_control.entered = 0;
    g_control.released = !block;
    g_control.result = result;
    g_control.wait_calls = 0;
    g_control.status_calls = 0;
    g_control.destroyed_fence_count = 0;
    memset(g_control.destroyed_fences, 0, sizeof(g_control.destroyed_fences));
    g_control.destroyed_command_pools = 0;
    g_control.destroyed_devices = 0;
    g_control.destroyed_instances = 0;
    pthread_mutex_unlock(&g_control.mutex);
}

static void
wait_until_entered(void)
{
    pthread_mutex_lock(&g_control.mutex);
    while (!g_control.entered)
        pthread_cond_wait(&g_control.condition, &g_control.mutex);
    pthread_mutex_unlock(&g_control.mutex);
}

static void
release_waiter(void)
{
    pthread_mutex_lock(&g_control.mutex);
    g_control.released = 1;
    pthread_cond_broadcast(&g_control.condition);
    pthread_mutex_unlock(&g_control.mutex);
}

static CudaVkContext *
fake_context(void)
{
    CudaVkContext *context = calloc(1, sizeof(*context));
    if (!context)
        return NULL;
    context->wait_mode = CUDA_VK_WAIT_BLOCKING;
    context->vk.WaitForFences = fake_wait_for_fences;
    context->vk.GetFenceStatus = fake_get_fence_status;
    context->vk.DestroyFence = fake_destroy_fence;
    context->vk.DestroyCommandPool = fake_destroy_command_pool;
    context->vk.DestroyDevice = fake_destroy_device;
    context->vk.DestroyInstance = fake_destroy_instance;
    return context;
}

static uintptr_t
add_submission(CudaVkContext *context, uintptr_t fence_id)
{
    struct CudaVkSubmission *submission = calloc(1, sizeof(*submission));
    if (!submission)
        return 0;
    submission->fence = (VkFence)fence_id;
    append_submission(context, submission, NULL);
    return submission->serial;
}

static int
fence_destroyed(uintptr_t fence_id)
{
    unsigned int count = g_control.destroyed_fence_count;
    if (count > sizeof(g_control.destroyed_fences) /
                    sizeof(g_control.destroyed_fences[0]))
        count = sizeof(g_control.destroyed_fences) /
                sizeof(g_control.destroyed_fences[0]);
    for (unsigned int index = 0; index < count; ++index) {
        if (g_control.destroyed_fences[index] == fence_id)
            return 1;
    }
    return 0;
}

struct WaitThread {
    CudaVkWaitTicket *ticket;
    int result;
    char error[256];
};

static void *
wait_thread_main(void *opaque)
{
    struct WaitThread *wait = opaque;
    wait->result = cuda_vk_wait_ticket_wait(wait->ticket, wait->error,
                                            sizeof(wait->error));
    return NULL;
}

static int
test_query_retires_pinned_fence_during_wait(void)
{
    reset_control(1, VK_SUCCESS);
    CudaVkContext *context = fake_context();
    CudaVkWaitTicket *ticket = NULL;
    if (!context || add_submission(context, 0x101u) != 1 ||
        cuda_vk_wait_ticket_prepare(context, 1, CUDA_VK_WAIT_BLOCKING,
                                    &ticket, NULL, 0) != 0 ||
        !ticket || context->child_count != 1)
        return 0;

    struct WaitThread wait = {.ticket = ticket};
    pthread_t thread;
    if (pthread_create(&thread, NULL, wait_thread_main, &wait) != 0)
        return 0;
    wait_until_entered();

    /* This models another Driver-locked thread submitting and querying while
     * the first thread has suspended that lock around vkWaitForFences. */
    if (add_submission(context, 0x102u) != 2 ||
        wait_for_serial(context, 2, 0, NULL, 0) != 0 ||
        context->completed_serial != 2 ||
        context->pending_submission_count != 0 ||
        fence_destroyed(0x101u) || !fence_destroyed(0x102u)) {
        release_waiter();
        pthread_join(thread, NULL);
        return 0;
    }

    release_waiter();
    if (pthread_join(thread, NULL) != 0 || wait.result != 0 ||
        cuda_vk_wait_ticket_finish(&ticket, NULL, 0) != 0 || ticket ||
        context->child_count != 0 || !fence_destroyed(0x101u) ||
        g_control.destroyed_fence_count != 2)
        return 0;
    free(context);
    return 1;
}

static int
test_destroy_waits_for_context_pin(void)
{
    reset_control(1, VK_SUCCESS);
    CudaVkContext *context = fake_context();
    CudaVkWaitTicket *ticket = NULL;
    if (!context || add_submission(context, 0x201u) != 1 ||
        cuda_vk_wait_ticket_prepare(context, 1, CUDA_VK_WAIT_BLOCKING,
                                    &ticket, NULL, 0) != 0 ||
        !ticket)
        return 0;
    context->instance = (VkInstance)(uintptr_t)1;
    context->device = (VkDevice)(uintptr_t)2;
    context->command_pool = (VkCommandPool)(uintptr_t)3;

    struct WaitThread wait = {.ticket = ticket};
    pthread_t thread;
    if (pthread_create(&thread, NULL, wait_thread_main, &wait) != 0)
        return 0;
    wait_until_entered();
    cuda_vk_context_destroy(context);
    if (g_control.destroyed_command_pools != 0 ||
        g_control.destroyed_devices != 0 ||
        g_control.destroyed_instances != 0) {
        release_waiter();
        pthread_join(thread, NULL);
        return 0;
    }

    release_waiter();
    if (pthread_join(thread, NULL) != 0 || wait.result != 0 ||
        cuda_vk_wait_ticket_finish(&ticket, NULL, 0) != 0 || ticket ||
        g_control.destroyed_command_pools != 1 ||
        g_control.destroyed_devices != 1 ||
        g_control.destroyed_instances != 1 ||
        g_control.destroyed_fence_count != 1)
        return 0;
    return 1;
}

static int
test_error_propagation_and_poison(void)
{
    reset_control(0, VK_ERROR_DEVICE_LOST);
    CudaVkContext *context = fake_context();
    CudaVkWaitTicket *ticket = NULL;
    if (!context || add_submission(context, 0x301u) != 1 ||
        cuda_vk_wait_ticket_prepare(context, 1, CUDA_VK_WAIT_BLOCKING,
                                    &ticket, NULL, 0) != 0 ||
        !ticket)
        return 0;
    char error[256] = {0};
    if (cuda_vk_wait_ticket_wait(ticket, error, sizeof(error)) == 0 ||
        context->poisoned ||
        cuda_vk_wait_ticket_finish(&ticket, error, sizeof(error)) == 0 ||
        ticket || !strstr(error, "VK_ERROR_DEVICE_LOST") ||
        g_control.destroyed_fence_count != 0 ||
        g_control.destroyed_devices != 0 ||
        g_control.destroyed_instances != 0)
        return 0;
    return 1;
}

static int
test_wait_mode_snapshot_and_completed_fast_path(void)
{
    reset_control(0, VK_SUCCESS);
    CudaVkContext *context = fake_context();
    CudaVkWaitTicket *ticket = NULL;
    if (!context || add_submission(context, 0x401u) != 1 ||
        cuda_vk_wait_ticket_prepare(context, 1, CUDA_VK_WAIT_SPIN,
                                    &ticket, NULL, 0) != 0 ||
        !ticket)
        return 0;
    context->wait_mode = CUDA_VK_WAIT_BLOCKING;
    if (cuda_vk_wait_ticket_wait(ticket, NULL, 0) != 0 ||
        g_control.status_calls != 1 || g_control.wait_calls != 0 ||
        cuda_vk_wait_ticket_finish(&ticket, NULL, 0) != 0 || ticket ||
        g_control.wait_calls != 0)
        return 0;

    context->completed_serial = 1;
    if (cuda_vk_wait_ticket_prepare(context, 1, CUDA_VK_WAIT_BLOCKING,
                                    &ticket, NULL, 0) != 0 || ticket)
        return 0;
    free(context);
    return 1;
}

int
main(void)
{
    if (!test_query_retires_pinned_fence_during_wait()) {
        fputs("backend fence wait host test: query retirement/pin failed\n", stderr);
        return 1;
    }
    if (!test_destroy_waits_for_context_pin()) {
        fputs("backend fence wait host test: context destroy pin failed\n", stderr);
        return 1;
    }
    if (!test_error_propagation_and_poison()) {
        fputs("backend fence wait host test: poison/error propagation failed\n", stderr);
        return 1;
    }
    if (!test_wait_mode_snapshot_and_completed_fast_path()) {
        fputs("backend fence wait host test: wait mode/completed path failed\n", stderr);
        return 1;
    }
    puts("backend fence wait host test passed: unlocked wait, pins, retirement, poison, and mode snapshot");
    return 0;
}
