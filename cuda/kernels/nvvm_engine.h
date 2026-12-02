#ifndef NVK_NVVM_ENGINE_H
#define NVK_NVVM_ENGINE_H

#include "../nvvm_compile_internal.h"

nvvmResult nvk_llvm_nvvm_versions(int versions[6]);
void nvk_llvm_nvvm_run(const struct nvk_nvvm_backend_request *request,
                       struct nvk_nvvm_backend_reply *reply);
nvvmResult nvk_vendor_nvvm_versions(int versions[6]);
void nvk_vendor_nvvm_run(const struct nvk_nvvm_backend_request *request,
                         struct nvk_nvvm_backend_reply *reply);

#endif
