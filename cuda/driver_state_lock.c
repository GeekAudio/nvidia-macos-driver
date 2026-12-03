#include "driver_state_lock.h"

#include <limits.h>
#include <pthread.h>
#include <stdlib.h>

static pthread_mutex_t driver_state_mutex = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local unsigned int lock_depth;

bool nvk_cuda_driver_state_lock(void)
{
    if (lock_depth == UINT_MAX)
        return false;
    if (lock_depth == 0 && pthread_mutex_lock(&driver_state_mutex) != 0)
        return false;
    ++lock_depth;
    return true;
}

void nvk_cuda_driver_state_unlock(void)
{
    if (lock_depth == 0)
        abort();
    --lock_depth;
    if (lock_depth == 0 && pthread_mutex_unlock(&driver_state_mutex) != 0)
        abort();
}

unsigned int nvk_cuda_driver_state_suspend(void)
{
    unsigned int depth = lock_depth;
    if (depth == 0)
        return 0;
    lock_depth = 0;
    if (pthread_mutex_unlock(&driver_state_mutex) != 0)
        abort();
    return depth;
}

void nvk_cuda_driver_state_resume(unsigned int depth)
{
    if (depth == 0)
        return;
    if (lock_depth != 0 || pthread_mutex_lock(&driver_state_mutex) != 0)
        abort();
    lock_depth = depth;
}
