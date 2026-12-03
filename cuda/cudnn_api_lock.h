#ifndef NVK_CUDNN_API_LOCK_H
#define NVK_CUDNN_API_LOCK_H

/*
 * The cuDNN compatibility layer keeps descriptors and backend objects in
 * registries shared across translation units. Guard each exported entrypoint
 * for its full duration so returned registry pointers cannot be freed while
 * another API call is using them. The mutex is recursive for cuDNN's existing
 * nested API calls and synchronous diagnostic callbacks.
 */
typedef struct nvk_cudnn_api_guard {
  unsigned active;
} nvk_cudnn_api_guard;

void nvk_cudnn_api_lock_enter(nvk_cudnn_api_guard *guard);
void nvk_cudnn_api_lock_leave(nvk_cudnn_api_guard *guard);
unsigned nvk_cudnn_api_lock_suspend(void);
void nvk_cudnn_api_lock_resume(unsigned depth);
unsigned nvk_cudnn_api_lock_active_count(void);

#if defined(__clang__) || defined(__GNUC__)
#define NVK_CUDNN_API_GUARD()                                             \
  nvk_cudnn_api_guard nvk_cudnn_api_guard_scope                           \
      __attribute__((cleanup(nvk_cudnn_api_lock_leave))) = {0};            \
  nvk_cudnn_api_lock_enter(&nvk_cudnn_api_guard_scope)
#else
#error "The cuDNN API guard requires a compiler with cleanup attributes"
#endif

#endif
