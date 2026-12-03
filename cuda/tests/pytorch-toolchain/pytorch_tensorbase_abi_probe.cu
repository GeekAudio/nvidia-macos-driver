#include <ATen/core/TensorBase.h>

__host__ void nvk_pytorch_tensorbase_abi_probe(const at::TensorBase& tensor) {
  (void)tensor.const_data_ptr<float>();
  (void)tensor.const_data_ptr<double>();
  (void)tensor.const_data_ptr<c10::Half>();
  (void)tensor.const_data_ptr<const c10::Half>();
  (void)tensor.const_data_ptr<c10::qint8>();
}
