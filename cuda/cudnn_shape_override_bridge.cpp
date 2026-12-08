#include "cudnn_backend_internal.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

extern "C" cudnnStatus_t nvk_cudnn_snapshot_shape_rows(
    const void *frontend_vector_address, void **storage_out,
    size_t *row_count_out)
{
  if (!storage_out || !row_count_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *storage_out = nullptr;
  *row_count_out = 0;
  if (!frontend_vector_address)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;

  /* NVIDIA Frontend v1.33 passes the address of its
   * std::vector<std::vector<int64_t>> object directly as the one
   * CUDNN_TYPE_VOID_PTR element. Decode that exact C++ type here, then store
   * only owned, fixed-width POD rows in the Backend descriptor. */
  const auto &frontend_rows =
      *static_cast<const std::vector<std::vector<int64_t>> *>(
          frontend_vector_address);
  const size_t count = frontend_rows.size();
  constexpr size_t rows_offset = sizeof(nvk_cudnn_shape_override_storage);
  if (count > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
      count > (std::numeric_limits<size_t>::max() - rows_offset) /
                  sizeof(nvk_cudnn_shape_row))
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;

  const size_t allocation_size = rows_offset + count * sizeof(nvk_cudnn_shape_row);
  void *allocation = std::calloc(1, allocation_size);
  if (!allocation)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  auto *storage =
      ::new (allocation) nvk_cudnn_shape_override_storage{};
  storage->count = count;
  nvk_cudnn_shape_row *rows = nvk_cudnn_shape_override_rows(storage);

  for (size_t index = 0; index < count; ++index) {
    const auto &row = frontend_rows[index];
    if (row.size() > NVK_CUDNN_SHAPE_OVERRIDE_MAX_RANK) {
      std::free(storage);
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    }
    ::new (static_cast<void *>(rows + index)) nvk_cudnn_shape_row{};
    rows[index].rank = static_cast<int>(row.size());
    if (!row.empty()) {
      std::memcpy(rows[index].values, row.data(),
                  row.size() * sizeof(int64_t));
    }
  }

  *storage_out = storage;
  *row_count_out = count;
  return CUDNN_STATUS_SUCCESS;
}
