#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/EmptyTensor.h>
#include <ATen/cuda/detail/LazyNVRTC.h>
#include <ATen/cuda/jiterator.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <ATen/ops/empty_native.h>
#include <ATen/ops/empty_strided_native.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace c10::cuda::_internal {
void setHasPrimaryContext(bool (*query)(DeviceIndex));
}

namespace at {
namespace {

// The ATen slice links upstream allocation and LazyNVRTC without the optional
// CUDAHooks integrations for libraries outside this harness.
class CUDAHooks final : public CUDAHooksInterface {
public:
    explicit CUDAHooks(CUDAHooksArgs) {}

    void init() const override
    {
        c10::cuda::CUDACachingAllocator::init(c10::cuda::device_count());
    }

    const cuda::NVRTC& nvrtc() const override
    {
        return cuda::detail::lazyNVRTC;
    }
};
REGISTER_CUDA_HOOKS(CUDAHooks);

}
namespace native {

// These native entries forward the generated registration to ATen's CUDA
// tensor factory, as they do in TensorFactories.cu.
Tensor empty_cuda(IntArrayRef size, std::optional<ScalarType> dtype,
                  std::optional<Layout> layout, std::optional<Device> device,
                  std::optional<bool> pin_memory, std::optional<MemoryFormat> format)
{
    return at::detail::empty_cuda(size, dtype, layout, device, pin_memory, format);
}

Tensor empty_strided_cuda(IntArrayRef size, IntArrayRef stride,
                          std::optional<ScalarType> dtype, std::optional<Layout> layout,
                          std::optional<Device> device, std::optional<bool> pin_memory)
{
    return at::detail::empty_strided_cuda(size, stride, dtype, layout, device, pin_memory);
}

}
}

namespace {

void check(cudaError_t result)
{
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

bool has_primary_context(c10::DeviceIndex device)
{
    unsigned int flags = 0;
    int active = 0;
    if (cuDevicePrimaryCtxGetState(device, &flags, &active) != CUDA_SUCCESS)
        throw std::runtime_error("cuDevicePrimaryCtxGetState failed");
    return active != 0;
}

void run_case(int64_t rows, int64_t columns, int64_t pitch, int round)
{
    const bool use_pitch = pitch != columns;
    const size_t slots = (rows - 1) * pitch + columns;
    const c10::Device device(c10::DeviceType::CUDA, 0);
    const at::TensorOptions options = at::TensorOptions().device(device).dtype(at::kFloat);
    const std::array<int64_t, 2> shape{rows, columns}, strides{pitch, 1};
    at::Tensor left = at::detail::empty_strided_cuda(shape, strides, options);
    const int64_t right_rows = use_pitch ? 1 : rows;
    const size_t right_slots = (right_rows - 1) * pitch + columns;
    at::Tensor right = at::detail::empty_strided_cuda({right_rows, columns}, strides, options);
    std::vector<float> a(slots, 12345.0f), b(right_slots, -54321.0f);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < columns; ++col) {
            const int64_t offset = row * pitch + col;
            a[offset] = static_cast<float>((offset + round) % 23 - 11) / 4.0f;
            if (row < right_rows)
                b[offset] = static_cast<float>((row + col + round) % 13 - 6) / 2.0f;
        }
    }
    check(cudaMemcpy(left.data_ptr(), a.data(), slots * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(right.data_ptr(), b.data(), right_slots * sizeof(float), cudaMemcpyHostToDevice));

    static const std::string code = R"(
        template <typename T>
        T nvk_aten_jit_add_scaled(T a, T b, double bias) {
            return a + b * T(0.25) + T(bias);
        }
    )";
    const c10::SmallVector<at::Tensor> inputs{left, right};
    const c10::SmallVector<at::Scalar> extra{at::Scalar(0.125 + round * 0.25)};
    const auto stream = c10::cuda::getStreamFromPool();
    {
        c10::cuda::CUDAStreamGuard guard(stream);
        auto output = at::cuda::CompileAndLaunchKernel(code, "nvk_aten_jit_add_scaled",
                                                       1, inputs, extra, false).at(0);
        if (output.sizes() != left.sizes() || output.scalar_type() != at::kFloat ||
            !output.is_cuda())
            throw std::runtime_error("unexpected Jiterator output tensor");
        check(cudaGetLastError());
        stream.synchronize();
        const auto stride0 = output.stride(0);
        const auto stride1 = output.stride(1);
        std::vector<float> result((rows - 1) * stride0 + (columns - 1) * stride1 + 1);
        check(cudaMemcpy(result.data(), output.data_ptr(), result.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < columns; ++col) {
                const int64_t offset = row * pitch + col;
                const int64_t right_offset = use_pitch ? col : offset;
                const float expected = a[offset] + b[right_offset] * 0.25f + 0.125f + round * 0.25f;
                if (result[row * stride0 + col * stride1] != expected)
                    throw std::runtime_error("Jiterator output differs from CPU reference");
            }
        }
    }

    std::vector<float> readback(slots);
    check(cudaMemcpy(readback.data(), left.data_ptr(), slots * sizeof(float), cudaMemcpyDeviceToHost));
    if (readback != a)
        throw std::runtime_error("Jiterator modified the left input or pitch guards");
    readback.resize(right_slots);
    check(cudaMemcpy(readback.data(), right.data_ptr(), right_slots * sizeof(float),
                     cudaMemcpyDeviceToHost));
    if (readback != b)
        throw std::runtime_error("Jiterator modified the right input or pitch guards");
    std::printf("PASS ATen Jiterator FP32 %s, %lld GPU values, round %d\n",
                use_pitch ? "pitched with broadcast" : "contiguous",
                static_cast<long long>(rows * columns), round + 1);
}

void run_multi_output()
{
    constexpr int64_t count = 137;
    const c10::Device device(c10::DeviceType::CUDA, 0);
    auto input = at::detail::empty_cuda({count}, at::kFloat, device, std::nullopt);
    std::array<float, count> reference{}, plus{}, minus{};
    for (int64_t i = 0; i < count; ++i)
        reference[i] = static_cast<float>(i - 20) / 8.0f;
    check(cudaMemcpy(input.data_ptr(), reference.data(), sizeof(reference), cudaMemcpyHostToDevice));
    static const std::string code = R"(
        template <typename T>
        void nvk_aten_jit_pair(T input, T& plus, T& minus) {
            plus = input + T(0.5);
            minus = input - T(0.25);
        }
    )";
    const auto outputs = at::cuda::CompileAndLaunchKernel(code, "nvk_aten_jit_pair", 2,
                                                           {at::Tensor(input)}, {}, true);
    if (outputs.size() != 2)
        throw std::runtime_error("unexpected Jiterator output count");
    check(cudaMemcpy(plus.data(), outputs[0].data_ptr(), sizeof(plus), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(minus.data(), outputs[1].data_ptr(), sizeof(minus), cudaMemcpyDeviceToHost));
    for (int64_t i = 0; i < count; ++i) {
        if (plus[i] != reference[i] + 0.5f || minus[i] != reference[i] - 0.25f)
            throw std::runtime_error("Jiterator multi-output result differs from CPU reference");
    }
    std::puts("PASS ATen Jiterator return-by-reference kernel, 2 x 137 GPU values");
}
}

int main() try
{
    if (cuInit(0) != CUDA_SUCCESS)
        throw std::runtime_error("cuInit failed");
    c10::cuda::_internal::setHasPrimaryContext(has_primary_context);
    const c10::cuda::CUDAGuard device(0);
    const c10::InferenceMode inference;
    const auto* props = at::cuda::getCurrentDeviceProperties();
    std::printf("ATen Jiterator device %s sm_%d%d\n", props->name, props->major, props->minor);
    for (int round = 0; round < 2; ++round) {
        run_case(5, 211, 211, round);
        run_case(7, 19, 24, round);
    }
    run_multi_output();
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
