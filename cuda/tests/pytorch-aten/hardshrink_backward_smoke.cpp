#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/Activation.h>
#include <ATen/ops/hardshrink_backward.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/ScalarTypeToTypeMeta.h>
#include <c10/core/Storage.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace c10::cuda::_internal {
void setHasPrimaryContext(bool (*query)(DeviceIndex));
} // namespace c10::cuda::_internal

namespace at::native {
REGISTER_NO_CPU_DISPATCH(hardshrink_stub);
REGISTER_NO_CPU_DISPATCH(shrink_backward_stub);
} // namespace at::native

namespace {

constexpr int64_t guard_elements = 4;
constexpr float guard_value = 9876.5f;
constexpr float threshold = 0.5f;

void require(bool success, const char* operation)
{
    if (!success) {
        std::fprintf(stderr, "Failed: %s\n", operation);
        std::exit(1);
    }
}

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        std::fprintf(stderr, "Failed: %s: %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

bool has_primary_context(c10::DeviceIndex device)
{
    unsigned int flags = 0;
    int active = 0;
    require(cuDevicePrimaryCtxGetState(device, &flags, &active) == CUDA_SUCCESS,
            "cuDevicePrimaryCtxGetState");
    return active != 0;
}

void free_cuda_storage(void* pointer)
{
    (void)cudaFree(pointer);
}

at::Tensor make_cuda_tensor(int64_t elements, int64_t stride, size_t bytes)
{
    void* allocation = nullptr;
    check_cuda(cudaMalloc(&allocation, bytes), "cudaMalloc");
    const c10::Device device(c10::DeviceType::CUDA, 0);
    c10::DataPtr data(allocation, allocation, &free_cuda_storage, device);
    c10::Storage storage(c10::Storage::use_byte_size_t{}, bytes, std::move(data), nullptr, false);
    auto implementation = c10::make_intrusive<c10::TensorImpl>(
        std::move(storage), c10::DispatchKey::CUDA,
        c10::scalarTypeToTypeMeta(c10::ScalarType::Float));
    implementation->set_sizes_and_strides(
        std::array<int64_t, 1>{elements}, std::array<int64_t, 1>{stride}, guard_elements);
    return at::Tensor::wrap_tensor_impl(std::move(implementation));
}

void run_case(int64_t elements, int64_t stride)
{
    const size_t slots = 2 * guard_elements + (elements - 1) * stride + 1;
    const size_t bytes = slots * sizeof(float);
    std::vector<float> host_self(slots, guard_value);
    std::vector<float> host_grad(slots, guard_value);
    std::vector<float> actual(slots, guard_value);
    std::vector<float> expected(slots, guard_value);
    for (int64_t i = 0; i < elements; ++i) {
        const size_t position = guard_elements + i * stride;
        float self = (i % 13 - 6) / 4.0f;
        if (i % 29 == 27)
            self = std::numeric_limits<float>::quiet_NaN();
        else if (i % 29 == 28)
            self = std::numeric_limits<float>::infinity();
        const float grad = static_cast<float>(i + 1) * 0.125f;
        host_self[position] = self;
        host_grad[position] = grad;
        expected[position] = (self >= -threshold && self <= threshold) ? 0.0f : grad;
    }

    auto self = make_cuda_tensor(elements, stride, bytes);
    auto grad = make_cuda_tensor(elements, stride, bytes);
    auto grad_input = make_cuda_tensor(elements, stride, bytes);
    auto* self_storage = self.storage().mutable_data();
    auto* grad_storage = grad.storage().mutable_data();
    auto* output_storage = grad_input.storage().mutable_data();
    check_cuda(cudaMemcpy(self_storage, host_self.data(), bytes, cudaMemcpyHostToDevice),
               "upload self");
    check_cuda(cudaMemcpy(grad_storage, host_grad.data(), bytes, cudaMemcpyHostToDevice),
               "upload grad_out");
    check_cuda(cudaMemcpy(output_storage, actual.data(), bytes, cudaMemcpyHostToDevice),
               "upload output guards");

    auto& result = at::hardshrink_backward_out(
        grad_input, grad, self, c10::Scalar(threshold));
    require(&result == &grad_input, "at::hardshrink_backward_out returned the provided tensor");
    check_cuda(cudaGetLastError(), "at::hardshrink_backward_out CUDA launch");
    check_cuda(cudaDeviceSynchronize(), "synchronize at::hardshrink_backward_out");
    check_cuda(cudaMemcpy(actual.data(), output_storage, bytes, cudaMemcpyDeviceToHost),
               "read grad_input");

    for (size_t i = 0; i < slots; ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr,
                         "Stride %lld, storage slot %zu returned %g, expected %g\n",
                         static_cast<long long>(stride), i, actual[i], expected[i]);
            std::exit(1);
        }
    }
    std::printf(
        "PASS at::hardshrink_backward_out FP32, %lld values, stride %lld, guards intact\n",
        static_cast<long long>(elements), static_cast<long long>(stride));
}

} // namespace

int main() try
{
    require(cuInit(0) == CUDA_SUCCESS, "cuInit");
    c10::cuda::_internal::setHasPrimaryContext(has_primary_context);
    c10::cuda::CUDAGuard device_guard(0);
    c10::InferenceMode inference_guard;
    const auto* properties = at::cuda::getDeviceProperties(0);
    require(properties->major == 8 && properties->minor == 6, "sm_86 CUDA device");
    std::printf("ATen CUDAContext device %s sm_%d%d\n",
                properties->name, properties->major, properties->minor);

    run_case(1025, 1);
    run_case(129, 2);
    std::puts("NOTE this validates the ATen backward-out operator; it does not run autograd");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
