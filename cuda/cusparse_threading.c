#define _DARWIN_C_SOURCE 1
#include "cusparse_internal.h"

#include <limits.h>
#include <pthread.h>
#include <stdlib.h>

static pthread_mutex_t g_cusparse_component_mutex = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local unsigned int g_cusparse_component_lock_depth;

void nvk_cusparse_component_lock(void)
{
    if (g_cusparse_component_lock_depth == UINT_MAX)
        abort();
    if (g_cusparse_component_lock_depth == 0 &&
        pthread_mutex_lock(&g_cusparse_component_mutex) != 0)
        abort();
    ++g_cusparse_component_lock_depth;
}

void nvk_cusparse_component_unlock(void)
{
    if (g_cusparse_component_lock_depth == 0)
        abort();
    --g_cusparse_component_lock_depth;
    if (g_cusparse_component_lock_depth == 0 &&
        pthread_mutex_unlock(&g_cusparse_component_mutex) != 0)
        abort();
}

nvk_cusparse_lock_scope nvk_cusparse_component_lock_enter(void)
{
    nvk_cusparse_component_lock();
    return (nvk_cusparse_lock_scope){.held = true};
}

void nvk_cusparse_component_lock_cleanup(nvk_cusparse_lock_scope *scope)
{
    if (scope && scope->held) {
        scope->held = false;
        nvk_cusparse_component_unlock();
    }
}
