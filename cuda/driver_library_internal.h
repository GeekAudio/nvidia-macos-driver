#ifndef NVK_CUDA_DRIVER_LIBRARY_INTERNAL_H
#define NVK_CUDA_DRIVER_LIBRARY_INTERNAL_H

#include "cuda_subset.h"

/* Call with the Driver state lock held. Library contexts are opaque tokens. */
CUresult nvk_cuda_library_require_initialized(void);
CUresult nvk_cuda_library_validate_image(const uint8_t *image, size_t size);
CUresult nvk_cuda_library_materialize(CUlibrary library, const uint8_t *image, size_t size,
                                      CUcontext context, CUmodule *module);
CUresult nvk_cuda_library_load_in_context(CUlibrary library, const uint8_t *image, size_t size,
                                          CUcontext storage);
CUresult nvk_cuda_library_load_in_existing_contexts(CUlibrary library, const uint8_t *image,
                                                     size_t size);
CUresult nvk_cuda_library_prepare_context(CUcontext storage);
CUresult nvk_cuda_library_unload_modules(CUlibrary library);
CUresult nvk_cuda_library_runtime_image(CUmodule module,
                                        const struct nvk_cuda_registered_module *modules,
                                        const uint8_t **image, size_t *size);
void nvk_cuda_library_adopt_runtime_modules(CUlibrary library,
                                             const struct nvk_cuda_registered_module *modules);
CUresult nvk_cuda_library_reset_runtime_context(CUlibrary library, CUcontext context);
CUresult nvk_cuda_library_module_function(CUfunction *function, CUmodule module,
                                          CUcontext context, const char *name);
CUresult nvk_cuda_library_kernel_attribute(const uint8_t *image, size_t size,
                                           const char *name, int *value,
                                           CUfunction_attribute attribute, CUdevice device);
int nvk_cuda_library_get_dynamic_shared_setting(CUlibrary library, const char *name,
                                                 int *value);
void nvk_cuda_library_set_live_dynamic_shared(CUlibrary library, const char *name,
                                               int value);
CUresult nvk_cuda_library_kernel_param(const uint8_t *image, size_t size,
                                       const char *name, size_t index,
                                       size_t *offset, size_t *param_size);
int nvk_cuda_library_has_kernel(CUkernel kernel);
CUresult nvk_cuda_library_resolve_kernel(CUfunction *function, CUkernel kernel,
                                         CUcontext context);

#endif
