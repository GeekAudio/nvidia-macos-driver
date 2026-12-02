// Build against NVIDIA cuDNN Frontend and its matching official headers.
// The executable links only the macOS SDK libraries.
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <dlfcn.h>
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace cudnn_frontend {
void *cudnn_dlhandle = nullptr;
}

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS) throw std::runtime_error(cudnnGetErrorString(status));
}

void check(cudnn_frontend::error_t status) {
    if (status.is_bad()) throw std::runtime_error(status.get_message());
}

struct Handle {
    cudnnHandle_t value{};
    Handle() { check(cudnnCreate(&value)); }
    ~Handle() { cudnnDestroy(value); }
    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;
};

struct Buffer {
    void *ptr{};
    explicit Buffer(size_t bytes) { if (bytes) check(cudaMalloc(&ptr, bytes)); }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

void run() {
    namespace fe = cudnn_frontend;
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void *>(&cudaRuntimeGetVersion), &info)
        || setenv("CUDNN_FRONTEND_CUDART_LIB_NAME", info.dli_fname, 0) != 0)
        throw std::runtime_error("could not select the linked macOS Runtime library");
    if (!dladdr(reinterpret_cast<const void *>(&cudnnCreate), &info)
        || !(fe::cudnn_dlhandle = dlopen(info.dli_fname, RTLD_NOW)))
        throw std::runtime_error("could not open the linked macOS cuDNN library");

    Handle handle;
    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    const std::vector<int64_t> dims{1, 2, 3, 4}, strides{24, 12, 4, 1};
    auto x = graph.tensor(fe::graph::Tensor_attributes().set_name("x").set_dim(dims).set_stride(strides));
    auto w = graph.tensor(fe::graph::Tensor_attributes().set_name("w").set_dim({2, 2, 1, 1}).set_stride({2, 1, 1, 1}));
    auto b = graph.tensor(fe::graph::Tensor_attributes().set_name("bias").set_dim({1, 2, 1, 1}).set_stride({2, 1, 1, 1}));
    auto conv = graph.conv_fprop(x, w, fe::graph::Conv_fprop_attributes().set_padding({0, 0}).set_stride({1, 1}).set_dilation({1, 1}));
    conv->set_dim(dims).set_stride(strides);
    auto sum = graph.pointwise(conv, b, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::ADD));
    sum->set_dim(dims).set_stride(strides);
    auto y = graph.pointwise(sum, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::RELU_FWD));
    y->set_output(true).set_dim(dims).set_stride(strides);
    check(graph.validate());
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));

    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes <= 0) throw std::runtime_error("expected workspace for the virtual tensors");
    std::array<float, 24> input{}, output{};
    std::array<float, 4> weights{1, -2, -1, 0.5f};
    std::array<float, 2> bias{0.5f, -1};
    for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<int>(i % 7) - 3;
    Buffer dx(sizeof(input)), dw(sizeof(weights)), db(sizeof(bias)), dy(sizeof(output));
    Buffer workspace(static_cast<size_t>(workspace_bytes));
    check(cudaMemcpy(dx.ptr, input.data(), sizeof(input), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dw.ptr, weights.data(), sizeof(weights), cudaMemcpyHostToDevice));
    check(cudaMemcpy(db.ptr, bias.data(), sizeof(bias), cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, dx.ptr}, {w, dw.ptr}, {b, db.ptr}, {y, dy.ptr}};
    check(graph.execute(handle.value, bindings, workspace.ptr));
    check(cudaMemcpy(output.data(), dy.ptr, sizeof(output), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < output.size(); ++i) {
        const size_t c = i / 12, spatial = i % 12;
        const float expected = std::max(0.0f, input[spatial] * weights[2 * c] +
            input[12 + spatial] * weights[2 * c + 1] + bias[c]);
        if (output[i] != expected) {
            std::fprintf(stderr, "output[%zu] = %g, expected %g\n", i, output[i], expected);
            throw std::runtime_error("cuDNN Frontend numerical mismatch");
        }
    }
    std::printf("PASS NVIDIA cuDNN Frontend conv+bias+ReLU, %zu values, %lld workspace bytes\n",
                output.size(), static_cast<long long>(workspace_bytes));
}
}  // namespace

int main() {
    int result = 0;
    try { run(); } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        result = 1;
    }
    if (cudnn_frontend::cudnn_dlhandle) dlclose(cudnn_frontend::cudnn_dlhandle);
    return result;
}
