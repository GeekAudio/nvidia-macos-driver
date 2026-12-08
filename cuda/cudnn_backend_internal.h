#ifndef NVK_CUDNN_BACKEND_INTERNAL_H
#define NVK_CUDNN_BACKEND_INTERNAL_H

#include "include/cudnn_backend.h"
#include "cuda_subset.h"
#include "kernels/cudnn/norm_backward_abi.h"
#include "kernels/cudnn/norm_forward_abi.h"
#include "kernels/cudnn/sdpa_forward_abi.h"
#include "kernels/cudnn/sdpa_backward_abi.h"
#include "kernels/cudnn/softmax_f32_abi.h"

#include <pthread.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#define NVK_CUDNN_SHAPE_OVERRIDE_MAX_RANK 5

typedef struct nvk_cudnn_shape_row {
  int rank;
  int64_t values[NVK_CUDNN_SHAPE_OVERRIDE_MAX_RANK];
} nvk_cudnn_shape_row;

typedef struct nvk_cudnn_shape_overrides {
  size_t count;
  const int64_t *uids;
  const nvk_cudnn_shape_row *shapes;
  const nvk_cudnn_shape_row *strides;
} nvk_cudnn_shape_overrides;

/* Private storage for the Frontend vector-of-vectors attributes. The rows
 * follow this aligned header in the same allocation. These opaque attributes
 * are write-only through cudnnBackendGetAttribute(). */
typedef struct nvk_cudnn_shape_override_storage {
  size_t count;
  max_align_t row_alignment;
} nvk_cudnn_shape_override_storage;

static inline nvk_cudnn_shape_row *nvk_cudnn_shape_override_rows(
    nvk_cudnn_shape_override_storage *storage)
{
  return (nvk_cudnn_shape_row *)((unsigned char *)storage + sizeof(*storage));
}

static inline const nvk_cudnn_shape_row *nvk_cudnn_shape_override_rows_const(
    const nvk_cudnn_shape_override_storage *storage)
{
  return (const nvk_cudnn_shape_row *)((const unsigned char *)storage +
                                       sizeof(*storage));
}

typedef struct nvk_cudnn_backend_attribute {
  cudnnBackendAttributeName_t name;
  cudnnBackendAttributeType_t type;
  int64_t count;
  void *values;
} nvk_cudnn_backend_attribute;

struct cudnnBackendDescriptorStruct {
  uint64_t magic;
  cudnnBackendDescriptorType_t type;
  bool finalized;
  bool client_released;
  bool auto_destroy_when_unreferenced;
  bool destroy_pending;
  bool destroying;
  pthread_t owner;
  CUcontext context;
  nvk_cudnn_backend_attribute *attributes;
  size_t attribute_count;
  size_t dependent_count;
  void *implementation_data;
  struct cudnnBackendDescriptorStruct *next;
};

/* expected_type == (cudnnBackendDescriptorType_t)-1 skips the type check.
 * Returned attribute arrays are borrowed and remain valid until the owning
 * descriptor is changed or destroyed. */
cudnnStatus_t nvk_cudnn_backend_lookup(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendDescriptorType_t expected_type, bool require_finalized,
    struct cudnnBackendDescriptorStruct **entry_out);
cudnnStatus_t nvk_cudnn_backend_lookup_for_release(
    cudnnBackendDescriptor_t descriptor,
    struct cudnnBackendDescriptorStruct **entry_out);
cudnnStatus_t nvk_cudnn_backend_get_attribute_data(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attribute_name,
    cudnnBackendAttributeType_t attribute_type, const void **values_out,
    int64_t *count_out);
cudnnStatus_t nvk_cudnn_backend_get_shape_overrides(
    cudnnBackendDescriptor_t pack, nvk_cudnn_shape_overrides *out);

#ifdef __cplusplus
extern "C" {
#endif
cudnnStatus_t nvk_cudnn_snapshot_shape_rows(
    const void *frontend_vector_address, void **storage_out,
    size_t *row_count_out);
#ifdef __cplusplus
}
#endif
cudnnStatus_t nvk_cudnn_backend_create_internal(
    cudnnBackendDescriptorType_t descriptor_type,
    cudnnBackendDescriptor_t *descriptor_out);
cudnnStatus_t nvk_cudnn_backend_create_owned_internal(
    cudnnBackendDescriptorType_t descriptor_type,
    cudnnBackendDescriptor_t *descriptor_out);
cudnnStatus_t nvk_cudnn_backend_set_internal(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attribute_name,
    cudnnBackendAttributeType_t attribute_type, int64_t element_count,
    const void *array_of_elements);
cudnnStatus_t nvk_cudnn_backend_mark_finalized(
    cudnnBackendDescriptor_t descriptor);
cudnnStatus_t nvk_cudnn_backend_retain_internal(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendDescriptorType_t expected_type);
void nvk_cudnn_backend_release_internal(void *descriptor);
void nvk_cudnn_backend_reap_pending_internal(void);

/* Implemented by cudnn_graph_plan.c. Graph-specific validation may add
 * read-only attributes with the internal setter before marking finalization. */
cudnnStatus_t nvk_cudnn_graph_finalize_descriptor(
    cudnnBackendDescriptor_t descriptor);
cudnnStatus_t nvk_cudnn_graph_get_attribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attribute_name,
    cudnnBackendAttributeType_t attribute_type, int64_t *element_count,
    void *array_of_elements);
cudnnStatus_t nvk_cudnn_graph_destroy_descriptor(
    cudnnBackendDescriptor_t descriptor);

cudnnStatus_t nvk_cudnn_graph_sdpa_backward_prepare(cudnnHandle_t candidate,
                                                   bool bias, bool dbias, bool dsink);
cudnnStatus_t nvk_cudnn_graph_sdpa_backward_launch(
    cudnnHandle_t handle, const nvk_cudnn_sdpa_backward_sink_params *params);

cudnnStatus_t nvk_cudnn_graph_softmax_prepare(cudnnHandle_t candidate, bool sink);
cudnnStatus_t nvk_cudnn_graph_softmax_launch(
    cudnnHandle_t handle, const nvk_cudnn_graph_softmax_sink_params *params);

cudnnStatus_t nvk_cudnn_graph_sdpa_forward_prepare(cudnnHandle_t candidate, bool bias, bool sink);
cudnnStatus_t nvk_cudnn_graph_sdpa_forward_launch(
    cudnnHandle_t handle, const nvk_cudnn_sdpa_forward_sink_params *params, uint32_t rows);

cudnnStatus_t nvk_cudnn_graph_norm_forward_prepare(cudnnHandle_t candidate);
cudnnStatus_t nvk_cudnn_graph_norm_forward_launch(
    cudnnHandle_t handle, const nvk_cudnn_norm_forward_params *params);
cudnnStatus_t nvk_cudnn_graph_norm_backward_prepare(cudnnHandle_t candidate);
cudnnStatus_t nvk_cudnn_graph_norm_backward_launch(
    cudnnHandle_t handle, const nvk_cudnn_norm_backward_params *params);

#endif
