// Build against NVIDIA cuDNN Frontend and its matching official headers.
// The executable links only the macOS SDK libraries.
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include "cudnn_test_float16.h"
#include <dlfcn.h>
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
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

struct Replay {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};

    Replay() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Replay() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
    }
    Replay(const Replay &) = delete;
    Replay &operator=(const Replay &) = delete;
};

void open_libraries() {
    namespace fe = cudnn_frontend;
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void *>(&cudaRuntimeGetVersion), &info)
        || setenv("CUDNN_FRONTEND_CUDART_LIB_NAME", info.dli_fname, 0) != 0)
        throw std::runtime_error("could not select the linked macOS Runtime library");
    if (!dladdr(reinterpret_cast<const void *>(&cudnnCreate), &info)
        || !(fe::cudnn_dlhandle = dlopen(info.dli_fname, RTLD_NOW)))
        throw std::runtime_error("could not open the linked macOS cuDNN library");
}

void run_convolution(Handle &handle) {
    namespace fe = cudnn_frontend;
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

void run_pointwise_arithmetic(Handle &handle) {
    namespace fe = cudnn_frontend;
    constexpr size_t element_count = 8;
    constexpr size_t operation_count = 16;
    const auto half = fe::DataType_t::HALF;
    const auto bfloat16 = fe::DataType_t::BFLOAT16;
    fe::graph::Graph graph;
    graph.set_io_data_type(half)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    const std::vector<int64_t> dimensions{1, 1, 2, 4};
    const std::vector<int64_t> strides{8, 8, 4, 1};
    auto x = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("pointwise_x").set_dim(dimensions).set_stride(strides));
    auto b = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("pointwise_b").set_dim({1, 1, 1, 4}).set_stride({4, 4, 4, 1})
        .set_data_type(bfloat16));
    auto divisor = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("pointwise_divisor").set_dim(dimensions).set_stride(strides));
    auto log_input = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("pointwise_log_input").set_dim(dimensions).set_stride(strides)
        .set_data_type(half));
    auto make_output = [&](std::shared_ptr<fe::graph::Tensor_attributes> tensor) {
        tensor->set_output(true).set_dim(dimensions).set_stride(strides)
            .set_data_type(fe::DataType_t::FLOAT);
        return tensor;
    };
    auto difference = make_output(graph.pointwise(x, b,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::SUB)));
    auto quotient = make_output(graph.pointwise(x, divisor,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::DIV)));
    auto exponential = make_output(graph.pointwise(x,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::EXP)));
    auto logarithm = make_output(graph.pointwise(log_input,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::LOG)));
    auto absolute = make_output(graph.pointwise(x,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::ABS)));
    auto negative = make_output(graph.pointwise(x,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::NEG)));
    auto identity = make_output(graph.pointwise(x,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::IDENTITY)));
    auto square_root = make_output(graph.pointwise(divisor,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::SQRT)));
    auto reciprocal_square_root = make_output(graph.pointwise(divisor,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::RSQRT)));
    auto reciprocal = make_output(graph.pointwise(divisor,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::RECIPROCAL)));
    auto minimum = make_output(graph.pointwise(x, b,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::MIN)));
    auto maximum = make_output(graph.pointwise(x, b,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::MAX)));
    auto hyperbolic_tangent = make_output(graph.pointwise(x,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::TANH_FWD)));
    auto sigmoid = make_output(graph.pointwise(x,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::SIGMOID_FWD)));
    constexpr float elu_alpha = 1.35f;
    auto elu = make_output(graph.pointwise(x,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::ELU_FWD)
            .set_elu_alpha(elu_alpha)));
    constexpr float swish_beta = 1.25f;
    auto swish = make_output(graph.pointwise(x,
        fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::SWISH_FWD)
            .set_swish_beta(swish_beta)));
    check(graph.validate());
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));

    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes < 0)
        throw std::runtime_error("negative workspace for pointwise graph");

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, element_count> x_values{
        -0.0f, qnan, 0.25f, qnan, -0.75f, 0.5f, 0.75f, -0.5f};
    const std::array<float, 4> b_values{0.0f, 2.0f, qnan, qnan};
    const std::array<float, element_count> divisor_values{
        0.5f, 1.0f, 2.0f, 4.0f, 2.0f, 4.0f, 0.5f, 1.0f};
    const std::array<float, element_count> log_values{
        0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 0.75f, 1.5f};
    std::array<uint16_t, element_count> x_packed{}, divisor_packed{}, log_packed{};
    std::array<uint16_t, 4> b_packed{};
    for (size_t i = 0; i < element_count; ++i) {
        x_packed[i] = cudnn_test_encode16(CUDNN_DATA_HALF, x_values[i]);
        divisor_packed[i] = cudnn_test_encode16(CUDNN_DATA_HALF, divisor_values[i]);
        log_packed[i] = cudnn_test_encode16(CUDNN_DATA_HALF, log_values[i]);
    }
    for (size_t i = 0; i < b_values.size(); ++i)
        b_packed[i] = cudnn_test_encode16(CUDNN_DATA_BFLOAT16, b_values[i]);
    Buffer x_device(sizeof(x_packed)), b_device(sizeof(b_packed));
    Buffer divisor_device(sizeof(divisor_packed));
    Buffer log_input_device(sizeof(log_packed));
    std::array<std::unique_ptr<Buffer>, operation_count> output_devices;
    for (auto &output : output_devices)
        output = std::make_unique<Buffer>(element_count * sizeof(float));
    Buffer workspace(static_cast<size_t>(workspace_bytes));
    check(cudaMemcpy(x_device.ptr, x_packed.data(), sizeof(x_packed), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b_device.ptr, b_packed.data(), sizeof(b_packed), cudaMemcpyHostToDevice));
    check(cudaMemcpy(divisor_device.ptr, divisor_packed.data(), sizeof(divisor_packed), cudaMemcpyHostToDevice));
    check(cudaMemcpy(log_input_device.ptr, log_packed.data(), sizeof(log_packed), cudaMemcpyHostToDevice));

    const std::array<std::shared_ptr<fe::graph::Tensor_attributes>, operation_count> outputs{
        difference, quotient, exponential, logarithm, absolute, negative,
        identity, square_root, reciprocal_square_root, reciprocal, minimum, maximum,
        hyperbolic_tangent, sigmoid, elu, swish};
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, x_device.ptr}, {b, b_device.ptr}, {divisor, divisor_device.ptr},
        {log_input, log_input_device.ptr}};
    for (size_t i = 0; i < operation_count; ++i)
        bindings.emplace(outputs[i], output_devices[i]->ptr);
    check(graph.execute(handle.value, bindings, workspace.ptr));
    std::array<std::array<float, element_count>, operation_count> actual{};
    for (size_t i = 0; i < operation_count; ++i)
        check(cudaMemcpy(actual[i].data(), output_devices[i]->ptr,
                         sizeof(actual[i]), cudaMemcpyDeviceToHost));
    const std::array<const char *, operation_count> operation_names{
        "SUB", "DIV", "EXP", "LOG", "ABS", "NEG", "IDENTITY",
        "SQRT", "RSQRT", "RECIPROCAL", "MIN", "MAX", "TANH_FWD",
        "SIGMOID_FWD", "ELU_FWD", "SWISH_FWD"};
    for (size_t i = 0; i < element_count; ++i) {
        const float x_value = cudnn_test_decode16(CUDNN_DATA_HALF, x_packed[i]);
        const float b_value = cudnn_test_decode16(CUDNN_DATA_BFLOAT16, b_packed[i % 4]);
        const float divisor_value = cudnn_test_decode16(CUDNN_DATA_HALF, divisor_packed[i]);
        const float log_value = cudnn_test_decode16(CUDNN_DATA_HALF, log_packed[i]);
        const std::array<float, 4> expected{
            x_value - b_value, x_value / divisor_value,
            std::exp(x_value), std::log(log_value)};
        const bool both_zero = x_value == 0.0f && b_value == 0.0f;
        const float min_value = both_zero
            ? (std::signbit(x_value) || std::signbit(b_value) ? -0.0f : 0.0f)
            : std::fmin(x_value, b_value);
        const float max_value = both_zero
            ? (std::signbit(x_value) && std::signbit(b_value) ? -0.0f : 0.0f)
            : std::fmax(x_value, b_value);
        const std::array<float, operation_count> expected_all{
            expected[0], expected[1], expected[2], expected[3],
            std::fabs(x_value), -x_value, x_value,
            std::sqrt(divisor_value), 1.0f / std::sqrt(divisor_value),
            1.0f / divisor_value, min_value, max_value,
            std::tanh(x_value), 1.0f / (1.0f + std::exp(-x_value)),
            x_value < 0.0f ? elu_alpha * (std::exp(x_value) - 1.0f) : x_value,
            x_value / (1.0f + std::exp(-swish_beta * x_value))};
        for (size_t operation = 0; operation < operation_count; ++operation) {
            const float actual_value = actual[operation][i];
            const float expected_value = expected_all[operation];
            if (std::isnan(expected_value)) {
                if (!std::isnan(actual_value))
                    throw std::runtime_error(std::string("cuDNN Frontend pointwise ") +
                        operation_names[operation] + " failed to propagate NaN");
                continue;
            }
            const float tolerance = 2.0e-5f + 2.0e-5f * std::fabs(expected_value);
            if (!std::isfinite(actual_value) ||
                std::fabs(actual_value - expected_value) > tolerance ||
                (expected_value == 0.0f && std::signbit(actual_value) != std::signbit(expected_value))) {
                std::fprintf(stderr,
                    "pointwise %s output[%zu] = %.9g, expected %.9g\n",
                    operation_names[operation], i, actual_value, expected_value);
                throw std::runtime_error("cuDNN Frontend pointwise numerical mismatch");
            }
        }
    }
    std::printf("PASS NVIDIA cuDNN Frontend pointwise SUB/DIV/EXP/LOG/ABS/NEG/IDENTITY/"
                "SQRT/RSQRT/RECIPROCAL/MIN/MAX/TANH/SIGMOID/ELU/SWISH, %zu values, FP16 X/divisor + "
                "BF16 broadcast B + FP32 Y; MIN/MAX ignore one NaN and preserve IEEE zero ordering\n",
                element_count);
}

template <typename Destination = uint16_t>
void run_convolution_gradients(Handle &handle, cudnnDataType_t type, bool volume = false) {
    namespace fe = cudnn_frontend;
    constexpr bool wide = std::is_same_v<Destination, float>;
    const auto storage = type == CUDNN_DATA_HALF ? fe::DataType_t::HALF : fe::DataType_t::BFLOAT16;
    fe::graph::Graph graph;
    graph.set_io_data_type(storage).set_intermediate_data_type(storage)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    const int depth = volume ? 3 : 1, area = volume ? 4 : 6, taps = volume ? 2 : 1;
    const int pad_depth = volume ? 1 : 0;
    const std::vector<int64_t> x_dims = volume ? std::vector<int64_t>{1, 2, 3, 2, 2}
                                                : std::vector<int64_t>{1, 2, 2, 3};
    const std::vector<int64_t> x_strides = volume ? std::vector<int64_t>{24, 1, 8, 4, 2}
                                                   : std::vector<int64_t>{12, 1, 6, 2};
    const std::vector<int64_t> y_dims = volume ? std::vector<int64_t>{1, 3, 3, 2, 2}
                                                : std::vector<int64_t>{1, 3, 2, 3};
    const std::vector<int64_t> y_strides = volume ? std::vector<int64_t>{36, 1, 12, 6, 3}
                                                   : std::vector<int64_t>{18, 1, 9, 3};
    const std::vector<int64_t> w_dims = volume ? std::vector<int64_t>{3, 2, 2, 1, 1}
                                                : std::vector<int64_t>{3, 2, 1, 1};
    const std::vector<int64_t> w_strides = volume ? std::vector<int64_t>{4, 1, 2, 2, 2}
                                                   : std::vector<int64_t>{2, 1, 2, 2};
    const std::vector<int64_t> post(volume ? 3 : 2, 0), units(post.size(), 1);
    std::vector<int64_t> pre = post;
    pre[0] = pad_depth;
    auto x = graph.tensor(fe::graph::Tensor_attributes().set_name("x").set_dim(x_dims).set_stride(x_strides));
    auto w = graph.tensor(fe::graph::Tensor_attributes().set_name("w").set_dim(w_dims).set_stride(w_strides));
    auto dy = graph.tensor(fe::graph::Tensor_attributes().set_name("dy").set_dim(y_dims).set_stride(y_strides));
    auto y = graph.conv_fprop(x, w, fe::graph::Conv_fprop_attributes()
                                         .set_pre_padding(pre).set_post_padding(post).set_stride(units).set_dilation(units));
    auto dx = graph.conv_dgrad(dy, w, fe::graph::Conv_dgrad_attributes()
                                           .set_pre_padding(pre).set_post_padding(post).set_stride(units).set_dilation(units));
    auto dw = graph.conv_wgrad(dy, x, fe::graph::Conv_wgrad_attributes()
                                           .set_pre_padding(pre).set_post_padding(post).set_stride(units).set_dilation(units));
    y->set_output(true).set_stride(y_strides);
    dx->set_output(true).set_dim(x_dims).set_stride(x_strides);
    dw->set_output(true).set_dim(w_dims).set_stride(w_strides);
    if constexpr (wide) {
        y->set_data_type(fe::DataType_t::FLOAT);
        dx->set_data_type(fe::DataType_t::FLOAT);
        dw->set_data_type(fe::DataType_t::FLOAT);
    }
    check(graph.validate());
    if (y->get_dim() != y_dims)
        throw std::runtime_error("unexpected convolution output dimensions");
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));

    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes != 0) throw std::runtime_error("unexpected convolution workspace size");
    std::vector<uint16_t> x_bits(depth * area * 2), w_bits(3 * taps * 2);
    std::vector<uint16_t> dy_bits(depth * area * 3);
    std::vector<Destination> dx_values(x_bits.size()), dw_values(w_bits.size());
    std::vector<Destination> y_values(dy_bits.size());
    const size_t dx_bytes = dx_values.size() * sizeof(Destination);
    const size_t dw_bytes = dw_values.size() * sizeof(Destination);
    const size_t out_bytes = y_values.size() * sizeof(Destination);
    const size_t x_bytes = x_bits.size() * sizeof(uint16_t);
    const size_t w_bytes = w_bits.size() * sizeof(uint16_t);
    const size_t y_bytes = dy_bits.size() * sizeof(uint16_t);
    const auto seed = [type](auto &buffer, int salt) {
        for (size_t i = 0; i < buffer.size(); ++i) {
            const float value = (static_cast<int>((i * 3u + salt) % 13u) - 6) * 0.125f;
            buffer[i] = cudnn_test_encode16(type, value);
        }
    };
    seed(x_bits, 2);
    seed(w_bits, 5);
    seed(dy_bits, 8);
    Buffer x_dev(x_bytes), w_dev(w_bytes), dy_dev(y_bytes);
    Buffer dx_dev(dx_bytes), dw_dev(dw_bytes), y_dev(out_bytes);
    check(cudaMemcpy(x_dev.ptr, x_bits.data(), x_bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(w_dev.ptr, w_bits.data(), w_bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dy_dev.ptr, dy_bits.data(), y_bytes, cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, x_dev.ptr}, {w, w_dev.ptr}, {dy, dy_dev.ptr},
        {dx, dx_dev.ptr}, {dw, dw_dev.ptr}, {y, y_dev.ptr}};
    check(graph.execute(handle.value, bindings, nullptr));
    check(cudaMemcpy(dx_values.data(), dx_dev.ptr, dx_bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(dw_values.data(), dw_dev.ptr, dw_bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y_values.data(), y_dev.ptr, out_bytes, cudaMemcpyDeviceToHost));

    std::vector<float> dx_ref(dx_values.size()), dw_ref(dw_values.size()), y_ref(y_values.size());
    for (int d = 0; d < depth; ++d)
        for (int spatial = 0; spatial < area; ++spatial)
            for (int k = 0; k < 3; ++k)
                for (int tap = 0; tap < taps; ++tap) {
                    const int id = d - pad_depth + tap;
                    if (id < 0 || id >= depth)
                        continue;
                    for (int c = 0; c < 2; ++c) {
                        const int ix = (id * area + spatial) * 2 + c;
                        const int iw = (k * taps + tap) * 2 + c;
                        const int iy = (d * area + spatial) * 3 + k;
                        const float xv = cudnn_test_decode16(type, x_bits[ix]);
                        const float wv = cudnn_test_decode16(type, w_bits[iw]);
                        const float dyv = cudnn_test_decode16(type, dy_bits[iy]);
                        y_ref[iy] += xv * wv;
                        dx_ref[ix] += dyv * wv;
                        dw_ref[iw] += xv * dyv;
                    }
                }
    const auto compare = [type](const auto &values, const auto &reference) {
        for (size_t i = 0; i < values.size(); ++i) {
            const Destination expected = wide ? static_cast<Destination>(reference[i])
                : static_cast<Destination>(cudnn_test_encode16(type, reference[i]));
            if (values[i] != expected)
                throw std::runtime_error("cuDNN Frontend convolution disagrees with CPU oracle");
        }
    };
    compare(y_values, y_ref);
    compare(dx_values, dx_ref);
    compare(dw_values, dw_ref);
    std::printf("PASS cuDNN Frontend %s%sconvolution %s, %zu forward and gradient values%s\n",
                wide ? "mixed " : "", volume ? "3D " : "",
                type == CUDNN_DATA_HALF ? "FP16" : "BF16",
                dx_values.size() + dw_values.size() + y_values.size(),
                volume ? ", asymmetric depth padding" : "");
}

void run_mixed_convolution_bias_relu(cudnnDataType_t type, bool volume) {
    namespace fe = cudnn_frontend;
    const auto storage = type == CUDNN_DATA_HALF ? fe::DataType_t::HALF : fe::DataType_t::BFLOAT16;
    const int depth = volume ? 2 : 1;
    Replay replay;
    Handle handle;
    check(cudnnSetStream(handle.value, replay.stream));
    fe::graph::Graph graph;
    graph.set_io_data_type(storage).set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    const std::vector<int64_t> x_dims = volume ? std::vector<int64_t>{1, 2, depth, 2, 3}
                                                : std::vector<int64_t>{1, 2, 2, 3};
    const std::vector<int64_t> x_strides = volume ? std::vector<int64_t>{24, 1, 12, 6, 2}
                                                   : std::vector<int64_t>{12, 1, 6, 2};
    const std::vector<int64_t> w_dims = volume ? std::vector<int64_t>{3, 2, 1, 1, 1}
                                                : std::vector<int64_t>{3, 2, 1, 1};
    const std::vector<int64_t> w_strides = volume ? std::vector<int64_t>{2, 1, 2, 2, 2}
                                                   : std::vector<int64_t>{2, 1, 2, 2};
    const std::vector<int64_t> y_dims = volume ? std::vector<int64_t>{1, 3, depth, 2, 3}
                                                : std::vector<int64_t>{1, 3, 2, 3};
    const std::vector<int64_t> y_strides = volume ? std::vector<int64_t>{56, 1, 28, 13, 3}
                                                   : std::vector<int64_t>{28, 1, 13, 3};
    auto channel_dims = y_dims, channel_strides = y_strides;
    std::fill(channel_dims.begin() + 2, channel_dims.end(), 1);
    std::fill(channel_strides.begin(), channel_strides.end(), 3);
    channel_strides[1] = 1;
    const std::vector<int64_t> padding(volume ? 3 : 2, 0), units(padding.size(), 1);
    auto x = graph.tensor(fe::graph::Tensor_attributes().set_name("x").set_dim(x_dims).set_stride(x_strides));
    auto w = graph.tensor(fe::graph::Tensor_attributes().set_name("w").set_dim(w_dims).set_stride(w_strides));
    auto b = graph.tensor(fe::graph::Tensor_attributes().set_name("bias").set_dim(channel_dims)
                              .set_stride(channel_strides).set_data_type(fe::DataType_t::FLOAT));
    auto gain = graph.tensor(fe::graph::Tensor_attributes().set_name("gain").set_dim(channel_dims)
                                 .set_stride(channel_strides));
    auto conv = graph.conv_fprop(x, w, fe::graph::Conv_fprop_attributes()
                                         .set_padding(padding).set_stride(units).set_dilation(units));
    conv->set_stride(y_strides);
    auto add = graph.pointwise(conv, b, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::ADD));
    add->set_stride(y_strides);
    auto mul = graph.pointwise(add, gain, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::MUL));
    mul->set_stride(y_strides);
    if (volume) mul->set_data_type(storage);
    auto y = graph.pointwise(mul, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::RELU_FWD));
    y->set_output(true).set_stride(y_strides);
    check(graph.validate());
    if (conv->get_dim() != y_dims || y->get_dim() != y_dims ||
        conv->get_data_type() != fe::DataType_t::FLOAT ||
        y->get_data_type() != storage || gain->get_data_type() != storage ||
        mul->get_data_type() != (volume ? storage : fe::DataType_t::FLOAT))
        throw std::runtime_error("unexpected convolution graph shape or storage type");
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));

    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes <= 0) throw std::runtime_error("expected workspace for FP32 intermediates");
    Buffer workspace(static_cast<size_t>(workspace_bytes));
    std::vector<uint16_t> input(depth * 12), output(depth * 28 + 1);
    std::array<uint16_t, 6> weights{};
    std::array<uint16_t, 3> gains{};
    std::array<float, 3> bias{0.189567f, -0.49637f, 0.003657f};
    const std::array<float, 6> initial_weights{0.3347f, -0.7209f, -0.8087f, 0.2241f, 0.1337f, 0.7121f};
    const std::array<float, 3> initial_gains{1.1289f, 0.6879f, -0.8873f};
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = cudnn_test_encode16(type, initial_weights[i]);
    for (size_t i = 0; i < gains.size(); ++i)
        gains[i] = cudnn_test_encode16(type, initial_gains[i]);
    const size_t input_bytes = input.size() * sizeof(uint16_t), output_bytes = output.size() * sizeof(uint16_t);
    Buffer x_dev(input_bytes), w_dev(sizeof(weights)), y_dev(output_bytes);
    Buffer b_dev(sizeof(bias)), gain_dev(sizeof(gains));
    check(cudaMemcpy(w_dev.ptr, weights.data(), sizeof(weights), cudaMemcpyHostToDevice));
    check(cudaMemcpy(gain_dev.ptr, gains.data(), sizeof(gains), cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, x_dev.ptr}, {w, w_dev.ptr}, {b, b_dev.ptr}, {gain, gain_dev.ptr}, {y, y_dev.ptr}};
    const uint16_t sentinel = cudnn_test_encode16(type, -77.0f);
    size_t compared = 0, changes_if_rounded_early = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < input.size(); ++i) {
            const float value = (static_cast<int>((i * 5u + pass * 7u) % 19u) - 9) * 0.1087f;
            input[i] = cudnn_test_encode16(type, value);
        }
        bias[0] += 0.037924f;
        std::fill(output.begin(), output.end(), sentinel);
        check(cudaMemcpy(x_dev.ptr, input.data(), input_bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(b_dev.ptr, bias.data(), sizeof(bias), cudaMemcpyHostToDevice));
        check(cudaMemcpy(y_dev.ptr, output.data(), output_bytes, cudaMemcpyHostToDevice));
        if (!replay.executable) {
            check(cudaStreamBeginCapture(replay.stream, cudaStreamCaptureModeThreadLocal));
            const auto captured = graph.execute(handle.value, bindings, workspace.ptr);
            const auto ended = cudaStreamEndCapture(replay.stream, &replay.graph);
            check(captured);
            check(ended);
            size_t nodes = 0;
            check(cudaGraphGetNodes(replay.graph, nullptr, &nodes));
            if (nodes != 4) throw std::runtime_error("mixed convolution graph must capture four kernels");
            check(cudaGraphInstantiateWithFlags(&replay.executable, replay.graph, 0));
        }
        check(cudaGraphLaunch(replay.executable, replay.stream));
        check(cudaStreamSynchronize(replay.stream));
        check(cudaMemcpy(output.data(), y_dev.ptr, output_bytes, cudaMemcpyDeviceToHost));

        std::vector<uint16_t> expected(output.size(), sentinel);
        for (int d = 0; d < depth; ++d)
            for (int h = 0; h < 2; ++h)
                for (int w_index = 0; w_index < 3; ++w_index)
                    for (int k = 0; k < 3; ++k) {
                        const int in = ((d * 2 + h) * 3 + w_index) * 2;
                        const int out = d * 28 + h * 13 + w_index * 3 + k;
                        float sum = 0.0f;
                        for (int c = 0; c < 2; ++c)
                            sum = std::fma(cudnn_test_decode16(type, input[in + c]),
                                           cudnn_test_decode16(type, weights[k * 2 + c]), sum);
                        const float scale = cudnn_test_decode16(type, gains[k]);
                        expected[out] = cudnn_test_encode16(type, std::max(0.0f, (sum + bias[k]) * scale));
                        const float rounded = cudnn_test_decode16(type, cudnn_test_encode16(type, sum));
                        const auto rounded_output = cudnn_test_encode16(type, std::max(0.0f, (rounded + bias[k]) * scale));
                        changes_if_rounded_early += rounded_output != expected[out];
                        ++compared;
                    }
        if (output != expected)
            throw std::runtime_error("mixed convolution CUDA graph output or pitch guard disagrees with CPU oracle");
    }
    if (!changes_if_rounded_early)
        throw std::runtime_error("mixed convolution test did not distinguish premature rounding");
    std::printf("PASS cuDNN Frontend mixed %dD conv+bias+mul+ReLU %s, %zu results, %zu differ with early rounding\n",
                volume ? 3 : 2, type == CUDNN_DATA_HALF ? "FP16" : "BF16",
                compared, changes_if_rounded_early);
}

void run_batched_projection(Handle &handle) {
    namespace fe = cudnn_frontend;
    constexpr int64_t batch = 2;
    constexpr int64_t rows = 3;
    constexpr int64_t input_features = 4;
    constexpr int64_t output_features = 3;
    constexpr size_t input_count = batch * rows * input_features;
    constexpr size_t weight_count = batch * input_features * output_features;
    constexpr size_t output_count = batch * rows * output_features;

    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    auto x = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("projection_x")
        .set_dim({batch, rows, input_features})
        .set_stride({rows * input_features, input_features, 1})
        .set_data_type(fe::DataType_t::FLOAT));
    auto weights = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("projection_weights")
        .set_dim({batch, input_features, output_features})
        .set_stride({input_features * output_features, output_features, 1})
        .set_data_type(fe::DataType_t::FLOAT));
    auto bias = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("projection_bias")
        .set_dim({1, 1, output_features})
        .set_stride({output_features, output_features, 1})
        .set_data_type(fe::DataType_t::FLOAT));

    const std::vector<int64_t> output_dims{batch, rows, output_features};
    const std::vector<int64_t> output_strides{rows * output_features, output_features, 1};
    auto product = graph.matmul(x, weights, fe::graph::Matmul_attributes()
        .set_name("batched_projection")
        .set_compute_data_type(fe::DataType_t::FLOAT));
    product->set_dim(output_dims).set_stride(output_strides).set_data_type(fe::DataType_t::FLOAT);
    auto biased = graph.pointwise(product, bias, fe::graph::Pointwise_attributes()
        .set_name("projection_bias_add")
        .set_mode(fe::PointwiseMode_t::ADD));
    biased->set_dim(output_dims).set_stride(output_strides).set_data_type(fe::DataType_t::FLOAT);
    auto y = graph.pointwise(biased, fe::graph::Pointwise_attributes()
        .set_name("projection_relu")
        .set_mode(fe::PointwiseMode_t::RELU_FWD));
    y->set_output(true).set_dim(output_dims).set_stride(output_strides).set_data_type(fe::DataType_t::FLOAT);

    check(graph.validate());
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));

    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes < 0) throw std::runtime_error("negative workspace size for batched projection");

    std::array<float, input_count> input{};
    std::array<float, weight_count> host_weights{};
    constexpr std::array<float, output_features> host_bias{0.5f, -0.75f, 0.25f};
    std::array<float, output_count> output{};
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 5) % 13) - 6) * 0.25f;
    for (size_t i = 0; i < host_weights.size(); ++i)
        host_weights[i] = static_cast<float>(static_cast<int>((i * 3) % 11) - 5) * 0.125f;

    Buffer dx(sizeof(input)), dw(sizeof(host_weights)), db(sizeof(host_bias)), dy(sizeof(output));
    Buffer workspace(static_cast<size_t>(workspace_bytes));
    check(cudaMemcpy(dx.ptr, input.data(), sizeof(input), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dw.ptr, host_weights.data(), sizeof(host_weights), cudaMemcpyHostToDevice));
    check(cudaMemcpy(db.ptr, host_bias.data(), sizeof(host_bias), cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, dx.ptr}, {weights, dw.ptr}, {bias, db.ptr}, {y, dy.ptr}};
    check(graph.execute(handle.value, bindings, workspace.ptr));
    check(cudaMemcpy(output.data(), dy.ptr, sizeof(output), cudaMemcpyDeviceToHost));

    size_t nonzero_reference_values = 0;
    float max_absolute_error = 0.0f;
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t m = 0; m < rows; ++m) {
            for (int64_t n = 0; n < output_features; ++n) {
                float accumulator = 0.0f;
                for (int64_t k = 0; k < input_features; ++k) {
                    const size_t x_index = static_cast<size_t>((b * rows + m) * input_features + k);
                    const size_t w_index = static_cast<size_t>((b * input_features + k) * output_features + n);
                    accumulator += input[x_index] * host_weights[w_index];
                }
                const size_t y_index = static_cast<size_t>((b * rows + m) * output_features + n);
                const float expected = std::max(0.0f, accumulator + host_bias[static_cast<size_t>(n)]);
                if (expected != 0.0f) ++nonzero_reference_values;
                const float absolute_error = std::fabs(output[y_index] - expected);
                max_absolute_error = std::max(max_absolute_error, absolute_error);
                if (!std::isfinite(output[y_index]) || absolute_error > 1.0e-5f) {
                    std::fprintf(stderr,
                                 "projection output[%zu] = %.9g, expected %.9g, abs error %.9g\n",
                                 y_index, output[y_index], expected, absolute_error);
                    throw std::runtime_error("cuDNN Frontend batched matmul+bias+ReLU mismatch");
                }
            }
        }
    }
    if (nonzero_reference_values == 0 || nonzero_reference_values == output_count)
        throw std::runtime_error("batched projection reference did not exercise mixed ReLU signs");
    std::printf("PASS NVIDIA cuDNN Frontend batched matmul+bias+ReLU, %zu values, %zu nonzero, "
                "max abs error %.9g, %lld workspace bytes\n",
                output.size(), nonzero_reference_values, max_absolute_error,
                static_cast<long long>(workspace_bytes));
}

void run_batchnorm_inference(Handle &handle, bool with_relu) {
    namespace fe = cudnn_frontend;
    using Tensor = fe::graph::Tensor_attributes;
    const std::vector<int64_t> dims = with_relu ? std::vector<int64_t>{2, 3, 3, 5}
                                               : std::vector<int64_t>{2, 3, 2, 3, 5};
    const std::vector<int64_t> x_strides = with_relu ? std::vector<int64_t>{64, 1, 20, 4}
                                                    : std::vector<int64_t>{132, 1, 64, 20, 4};
    const std::vector<int64_t> y_strides = with_relu ? std::vector<int64_t>{45, 15, 5, 1}
                                                    : std::vector<int64_t>{124, 39, 18, 6, 1};
    const std::vector<int64_t> parameter_dims = with_relu ? std::vector<int64_t>{1, 3, 1, 1}
                                                         : std::vector<int64_t>{1, 3, 1, 1, 1};
    const std::array<int64_t, 4> channel_strides{1, 2, 3, 4};
    const std::array<std::array<float, 3>, 4> parameter_values{{
        {0.5f, -0.5f, 1.0f}, {1.5f, 0.75f, 0.25f}, {2.0f, -1.5f, 0.875f},
        {-0.25f, 0.75f, -0.5f}}};

    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    auto x = graph.tensor(Tensor().set_name("x").set_dim(dims).set_stride(x_strides));
    std::array<std::shared_ptr<Tensor>, 4> parameters;
    const std::array<const char *, 4> names{"mean", "inverse_stddev", "scale", "bias"};
    for (size_t i = 0; i < parameters.size(); ++i) {
        auto strides = parameter_dims;
        strides[0] = 3 * channel_strides[i];
        strides[1] = channel_strides[i];
        parameters[i] = graph.tensor(Tensor().set_name(names[i]).set_dim(parameter_dims).set_stride(strides));
    }
    auto normalized = graph.batchnorm_inference(x, parameters[0], parameters[1],
        parameters[2], parameters[3], fe::graph::Batchnorm_inference_attributes().set_name("batchnorm"));
    normalized->set_dim(dims).set_stride(with_relu ? x_strides : y_strides);
    auto y = normalized;
    if (with_relu) {
        y = graph.pointwise(normalized, fe::graph::Pointwise_attributes()
            .set_name("relu").set_mode(fe::PointwiseMode_t::RELU_FWD));
    }
    y->set_output(true).set_dim(dims).set_stride(y_strides);
    check(graph.validate());
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (with_relu ? workspace_bytes <= 0 : workspace_bytes != 0)
        throw std::runtime_error("unexpected workspace requirement for batchnorm graph");

    // Four guard floats keep the supplied device pointers 16-byte aligned.
    constexpr size_t guard = 4, capacity = 288;
    constexpr float sentinel = -975.25f;
    std::array<float, capacity> host_x, output, expected;
    host_x.fill(sentinel);
    output.fill(sentinel);
    expected.fill(sentinel);
    size_t elements = 1;
    for (auto dim : dims) elements *= static_cast<size_t>(dim);
    size_t clamped = 0;
    for (size_t element = 0; element < elements; ++element) {
        size_t remaining = element, xi = guard, yi = guard, channel = 0;
        for (size_t axis = dims.size(); axis-- > 0;) {
            const size_t coordinate = remaining % static_cast<size_t>(dims[axis]);
            remaining /= static_cast<size_t>(dims[axis]);
            xi += coordinate * static_cast<size_t>(x_strides[axis]);
            yi += coordinate * static_cast<size_t>(y_strides[axis]);
            if (axis == 1) channel = coordinate;
        }
        const float input = (static_cast<int>((element * 17) % 31) - 15) * 0.1875f;
        host_x[xi] = input;
        const double z = (static_cast<double>(input) - parameter_values[0][channel]) *
            parameter_values[1][channel] * parameter_values[2][channel] + parameter_values[3][channel];
        clamped += with_relu && z < 0.0;
        expected[yi] = static_cast<float>(with_relu ? std::max(0.0, z) : z);
    }
    if (with_relu && (clamped == 0 || clamped == elements))
        throw std::runtime_error("batchnorm ReLU reference has no sign variation");
    Buffer dx(sizeof(host_x)), dy(sizeof(output)), workspace(static_cast<size_t>(workspace_bytes));
    check(cudaMemcpy(dx.ptr, host_x.data(), sizeof(host_x), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dy.ptr, output.data(), sizeof(output), cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<Tensor>, void *> bindings{
        {x, static_cast<float *>(dx.ptr) + guard}, {y, static_cast<float *>(dy.ptr) + guard}};
    std::array<Buffer, 4> device_parameters{Buffer(64), Buffer(64), Buffer(64), Buffer(64)};
    for (size_t i = 0; i < parameters.size(); ++i) {
        std::array<float, 16> host_parameter;
        host_parameter.fill(sentinel);
        for (size_t c = 0; c < 3; ++c)
            host_parameter[guard + c * channel_strides[i]] = parameter_values[i][c];
        check(cudaMemcpy(device_parameters[i].ptr, host_parameter.data(),
                         sizeof(host_parameter), cudaMemcpyHostToDevice));
        bindings.emplace(parameters[i], static_cast<float *>(device_parameters[i].ptr) + guard);
    }

    Buffer short_stats(sizeof(float));
    auto invalid = bindings;
    invalid.at(parameters[1]) = short_stats.ptr;
    if (!graph.execute(handle.value, invalid, workspace.ptr).is_bad())
        throw std::runtime_error("batchnorm accepted an undersized inverse standard deviation tensor");
    check(cudaMemcpy(output.data(), dy.ptr, sizeof(output), cudaMemcpyDeviceToHost));
    if (!std::all_of(output.begin(), output.end(), [](float v) { return v == sentinel; }))
        throw std::runtime_error("batchnorm wrote output after a failed binding check");

    check(graph.execute(handle.value, bindings, workspace.ptr));
    check(cudaMemcpy(output.data(), dy.ptr, sizeof(output), cudaMemcpyDeviceToHost));
    double error = 0;
    for (size_t i = 0; i < output.size(); ++i) {
        const double difference = std::fabs(static_cast<double>(output[i]) - expected[i]);
        if (!(difference <= 1e-6) || (expected[i] == sentinel && output[i] != sentinel)) {
            std::fprintf(stderr, "batchnorm graph rank %zu output[%zu] = %g, expected %g\n",
                         dims.size(), i, output[i], expected[i]);
            throw std::runtime_error("cuDNN Frontend batchnorm inference mismatch");
        }
        error = std::max(error, difference);
    }
    std::printf("PASS NVIDIA cuDNN Frontend rank-%zu batchnorm%s, %zu values, %zu clamped, "
                "max abs error %.9g, %lld workspace bytes\n", dims.size(),
                with_relu ? "+ReLU" : "", elements, clamped, error,
                static_cast<long long>(workspace_bytes));
}

void run_batchnorm_training(Handle &handle, bool running) {
    namespace fe = cudnn_frontend;
    using Tensor = fe::graph::Tensor_attributes;
    const std::vector<int64_t> dims = running ? std::vector<int64_t>{2, 3, 5, 17}
                                              : std::vector<int64_t>{2, 3, 2, 5, 9};
    const std::vector<int64_t> x_strides = running ? std::vector<int64_t>{367, 1, 70, 4}
                                                   : std::vector<int64_t>{404, 1, 190, 37, 4};
    auto y_strides = dims;
    y_strides.back() = 1;
    for (size_t i = dims.size() - 1; i > 0; --i)
        y_strides[i - 1] = y_strides[i] * dims[i];
    auto pdims = std::vector<int64_t>(dims.size(), 1);
    pdims[1] = dims[1];
    auto parameter_stride = [&](int64_t channels) {
        auto stride = std::vector<int64_t>(dims.size(), 1);
        stride[0] = 3 * channels;
        stride[1] = channels;
        return stride;
    };

    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    auto x = graph.tensor(Tensor().set_name("training_x").set_dim(dims).set_stride(x_strides));
    auto parameter = [&](const char *name, int64_t stride) {
        return graph.tensor(Tensor().set_name(name).set_dim(pdims).set_stride(parameter_stride(stride)));
    };
    auto scale = parameter("training_scale", 1);
    auto bias = parameter("training_bias", 2);
    auto previous_mean = running ? parameter("previous_mean", 3) : nullptr;
    auto previous_variance = running ? parameter("previous_variance", 4) : nullptr;
    auto epsilon = running ? graph.tensor(Tensor().set_name("epsilon").set_dim({1})
        .set_stride({1}).set_data_type(fe::DataType_t::FLOAT).set_is_pass_by_value(true))
        : graph.tensor(0.015625f);
    auto momentum = graph.tensor(Tensor().set_name("momentum").set_dim({1})
        .set_stride({1}).set_data_type(fe::DataType_t::FLOAT).set_is_pass_by_value(true));

    auto options = fe::graph::Batchnorm_attributes().set_name("training_batchnorm").set_epsilon(epsilon);
    if (running)
        options.set_previous_running_stats(previous_mean, previous_variance, momentum);
    auto [y, mean, inverse, next_mean, next_variance] = graph.batchnorm(x, scale, bias, options);
    y->set_output(true).set_dim(dims).set_stride(y_strides);
    auto dy_tensor = graph.tensor(Tensor().set_name("upstream_gradient").set_dim(dims).set_stride(y_strides));
    auto backward = fe::graph::Batchnorm_backward_attributes().set_name("training_backward")
        .set_saved_mean_and_inv_variance(mean, inverse);
    auto [dx_output, dscale_output, dbias_output] = graph.batchnorm_backward(dy_tensor, x, scale, backward);
    dx_output->set_output(true).set_dim(dims).set_stride(x_strides);
    dscale_output->set_output(true).set_dim(pdims).set_stride(parameter_stride(3));
    dbias_output->set_output(true).set_dim(pdims).set_stride(parameter_stride(7));
    std::shared_ptr<Tensor> replay;
    if (running) {
        mean->set_output(true).set_dim(pdims).set_stride(parameter_stride(4));
        inverse->set_output(true).set_dim(pdims).set_stride(parameter_stride(5));
        next_mean->set_output(true).set_dim(pdims).set_stride(parameter_stride(6));
        next_variance->set_output(true).set_dim(pdims).set_stride(parameter_stride(7));
        replay = graph.batchnorm_inference(x, mean, inverse, scale, bias,
            fe::graph::Batchnorm_inference_attributes().set_name("trained_stats_consumer"));
        replay->set_output(true).set_dim(dims).set_stride(y_strides);
    }
    check(graph.validate());
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    Buffer workspace(static_cast<size_t>(workspace_bytes));

    constexpr float guard = -9417.125f;
    constexpr size_t padding = 4;
    std::array<float, 1024> host_x;
    host_x.fill(guard);
    size_t elements = 1;
    for (auto extent : dims) elements *= static_cast<size_t>(extent);
    const size_t spatial = elements / 6, samples = spatial * 2;
    auto channel = [spatial](size_t index) { return (index / spatial) % 3; };
    std::vector<float> inputs(elements);
    std::vector<float> upstream(elements + 2 * padding, guard);
    for (size_t i = 0; i < elements; ++i)
        upstream[padding + i] = (static_cast<int>((i * 7) % 29) - 14) * 0.03125f;
    auto x_offset = [&](size_t index) {
        size_t offset = padding;
        for (size_t axis = dims.size(); axis-- > 0;) {
            offset += (index % dims[axis]) * x_strides[axis];
            index /= dims[axis];
        }
        return offset;
    };
    std::array<double, 3> means{}, variances{};
    for (size_t i = 0; i < elements; ++i) {
        const size_t c = channel(i);
        inputs[i] = (static_cast<int>((i * 19) % 43) - 21) * 0.125f + static_cast<float>(c);
        host_x[x_offset(i)] = inputs[i];
        means[c] += inputs[i] / static_cast<double>(samples);
    }
    for (size_t i = 0; i < elements; ++i) {
        const size_t c = channel(i);
        double delta = inputs[i] - means[c];
        variances[c] += delta * delta / samples;
    }

    Buffer dx(sizeof(host_x)), dy((elements + 2 * padding) * sizeof(float));
    Buffer upstream_device(upstream.size() * sizeof(float)), input_gradient(sizeof(host_x));
    Buffer scale_gradient(128), bias_gradient(128);
    check(cudaMemcpy(upstream_device.ptr, upstream.data(),
                     upstream.size() * sizeof(float), cudaMemcpyHostToDevice));
    Buffer replay_device(running ? (elements + 2 * padding) * sizeof(float) : 0);
    const std::array<std::shared_ptr<Tensor>, 8> parameter_tensors{
        scale, bias, previous_mean, previous_variance, mean, inverse, next_mean, next_variance};
    const std::array<size_t, 8> parameter_strides{1, 2, 3, 4, 4, 5, 6, 7};
    const std::array<std::array<float, 3>, 4> values{{
        {1.25f, -0.5f, 0.875f}, {-0.25f, 0.5f, 0.125f},
        {-1.0f, 0.5f, 7.0f}, {2.0f, 6.0f, 1.0f}}};
    std::array<Buffer, 8> parameters{Buffer(128), Buffer(128),
        Buffer(128), Buffer(128), Buffer(128), Buffer(128), Buffer(128), Buffer(128)};
    check(cudaMemcpy(dx.ptr, host_x.data(), sizeof(host_x), cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<Tensor>, void *> bindings{
        {x, static_cast<float *>(dx.ptr) + padding}, {y, static_cast<float *>(dy.ptr) + padding}};
    for (size_t i = 0; i < (running ? 8u : 2u); ++i) {
        std::array<float, 32> initial;
        initial.fill(guard);
        if (i < 4)
            for (size_t c = 0; c < 3; ++c)
                initial[padding + parameter_strides[i] * c] = values[i][c];
        check(cudaMemcpy(parameters[i].ptr, initial.data(), sizeof(initial), cudaMemcpyHostToDevice));
        bindings.emplace(parameter_tensors[i], static_cast<float *>(parameters[i].ptr) + padding);
    }
    bindings.emplace(dy_tensor, static_cast<float *>(upstream_device.ptr) + padding);
    bindings.emplace(dx_output, static_cast<float *>(input_gradient.ptr) + padding);
    bindings.emplace(dscale_output, static_cast<float *>(scale_gradient.ptr) + padding);
    bindings.emplace(dbias_output, static_cast<float *>(bias_gradient.ptr) + padding);
    std::array<float, 1024> expected_dx;
    std::array<float, 32> expected_dscale, expected_dbias;
    expected_dx.fill(guard);
    expected_dscale.fill(guard);
    expected_dbias.fill(guard);
    check(cudaMemcpy(input_gradient.ptr, expected_dx.data(), sizeof(expected_dx), cudaMemcpyHostToDevice));
    check(cudaMemcpy(scale_gradient.ptr, expected_dscale.data(), sizeof(expected_dscale), cudaMemcpyHostToDevice));
    check(cudaMemcpy(bias_gradient.ptr, expected_dbias.data(), sizeof(expected_dbias), cudaMemcpyHostToDevice));
    float epsilon_value = 0.015625f, momentum_value = 0.25f;
    if (running) {
        bindings.emplace(epsilon, &epsilon_value);
        bindings.emplace(momentum, &momentum_value);
        bindings.emplace(replay, static_cast<float *>(replay_device.ptr) + padding);
    }

    std::vector<float> result(elements + 2 * padding, guard), expected = result;
    check(cudaMemcpy(dy.ptr, result.data(), result.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (running) {
        check(cudaMemcpy(replay_device.ptr, result.data(), result.size() * sizeof(float), cudaMemcpyHostToDevice));
        auto invalid = bindings;
        invalid[epsilon] = reinterpret_cast<void *>(1);
        if (!graph.execute(handle.value, invalid, workspace.ptr).is_bad())
            throw std::runtime_error("training graph accepted an unreadable host epsilon");
        epsilon_value = -1.0f;
        if (!graph.execute(handle.value, bindings, workspace.ptr).is_bad())
            throw std::runtime_error("training graph accepted negative epsilon");
        epsilon_value = 0.015625f;
        momentum_value = 2.0f;
        if (!graph.execute(handle.value, bindings, workspace.ptr).is_bad())
            throw std::runtime_error("training graph accepted momentum outside [0,1]");
        check(cudaMemcpy(result.data(), dy.ptr, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::all_of(result.begin(), result.end(), [](float value) { return value == guard; }))
            throw std::runtime_error("training graph wrote data after failed scalar validation");
    }

    double max_error = 0;
    auto check_output = [&](const auto &actual, const auto &reference) {
        for (size_t i = 0; i < actual.size(); ++i) {
            double difference = std::fabs(static_cast<double>(actual[i]) - reference[i]);
            if (!(difference <= 1e-6) || (reference[i] == guard && actual[i] != guard)) {
                std::fprintf(stderr, "training rank %zu offset %zu: got %.9g expected %.9g\n",
                             dims.size(), i, actual[i], reference[i]);
                throw std::runtime_error("batchnorm training graph numerical mismatch");
            }
            max_error = std::max(max_error, difference);
        }
    };
    // Differentiate the CPU loss formed from the forward formula and upstream
    // weights. Evaluate each channel independently to avoid cancellation from
    // unrelated groups in the difference of two nearly equal losses.
    const double step = 1e-5;
    for (size_t c = 0; c < 3; ++c) {
        std::vector<size_t> positions;
        std::vector<double> channel_x, channel_dy;
        for (size_t i = 0; i < elements; ++i) {
            if (channel(i) != c) continue;
            positions.push_back(i);
            channel_x.push_back(inputs[i]);
            channel_dy.push_back(upstream[padding + i]);
        }
        auto loss = [&](double scale_value, double bias_value) {
            double mean_value = 0, variance_value = 0, loss_value = 0;
            for (double value : channel_x) mean_value += value / samples;
            for (double value : channel_x) {
                const double delta = value - mean_value;
                variance_value += delta * delta / samples;
            }
            const double deviation = std::sqrt(variance_value + epsilon_value);
            for (size_t i = 0; i < positions.size(); ++i)
                loss_value += channel_dy[i] *
                    ((channel_x[i] - mean_value) / deviation * scale_value + bias_value);
            return loss_value;
        };
        const double gamma = values[0][c], beta = values[1][c];
        expected_dscale[padding + c * 3] = static_cast<float>(
            (loss(gamma + step, beta) - loss(gamma - step, beta)) / (2 * step));
        expected_dbias[padding + c * 7] = static_cast<float>(
            (loss(gamma, beta + step) - loss(gamma, beta - step)) / (2 * step));
        for (size_t i = 0; i < positions.size(); ++i) {
            const double original = channel_x[i];
            channel_x[i] = original + step;
            const double plus = loss(gamma, beta);
            channel_x[i] = original - step;
            const double minus = loss(gamma, beta);
            channel_x[i] = original;
            expected_dx[x_offset(positions[i])] = static_cast<float>((plus - minus) / (2 * step));
        }
    }
    const std::array<float, 3> factors{0.25f, 0.0f, 1.0f};
    const size_t executions = running ? factors.size() : 1;
    for (size_t execution = 0; execution < executions; ++execution) {
        momentum_value = factors[execution];
        check(graph.execute(handle.value, bindings, workspace.ptr));
        for (size_t i = 0; i < elements; ++i) {
            size_t c = channel(i);
            double normalized = (inputs[i] - means[c]) / std::sqrt(variances[c] + epsilon_value);
            expected[padding + i] = static_cast<float>(normalized * values[0][c] + values[1][c]);
        }
        check(cudaMemcpy(result.data(), dy.ptr, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check_output(result, expected);
        std::array<float, 1024> actual_dx;
        std::array<float, 32> actual_dscale, actual_dbias;
        check(cudaMemcpy(actual_dx.data(), input_gradient.ptr, sizeof(actual_dx), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual_dscale.data(), scale_gradient.ptr, sizeof(actual_dscale), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual_dbias.data(), bias_gradient.ptr, sizeof(actual_dbias), cudaMemcpyDeviceToHost));
        check_output(actual_dx, expected_dx);
        check_output(actual_dscale, expected_dscale);
        check_output(actual_dbias, expected_dbias);
        if (!running) continue;
        // Validate the consumer using saved statistics and its own output guards.
        check(cudaMemcpy(result.data(), replay_device.ptr, result.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        check_output(result, expected);
        for (size_t i = 4; i < 8; ++i) {
            std::array<float, 32> stats{}, reference;
            reference.fill(guard);
            for (size_t c = 0; c < 3; ++c) {
                const double sample_variance = variances[c] * samples / (samples - 1);
                const std::array<double, 4> expected_stats{
                    means[c], 1.0 / std::sqrt(variances[c] + epsilon_value),
                    (1.0 - momentum_value) * values[2][c] + momentum_value * means[c],
                    (1.0 - momentum_value) * values[3][c] + momentum_value * sample_variance};
                reference[padding + parameter_strides[i] * c] = static_cast<float>(expected_stats[i - 4]);
            }
            check(cudaMemcpy(stats.data(), parameters[i].ptr, sizeof(stats), cudaMemcpyDeviceToHost));
            check_output(stats, reference);
        }
    }
    std::printf("PASS NVIDIA cuDNN Frontend rank-%zu batchnorm forward/backward, %zu data values and %zu gradients per execution, "
                "%zu executions, max abs error %.9g, %lld workspace bytes\n", dims.size(), elements, elements + 6,
                executions, max_error, static_cast<long long>(workspace_bytes));
}

void run_resample(Handle &handle, cudnn_frontend::ResampleMode_t mode,
                  cudnnDataType_t type = CUDNN_DATA_FLOAT) {
    namespace fe = cudnn_frontend;
    constexpr int C = 2, H = 3, W = 4, OH = 2, OW = 2;
    constexpr int span = 32;
    const bool max_pool = mode == fe::ResampleMode_t::MAXPOOL;
    const bool narrow = type != CUDNN_DATA_FLOAT;
    const fe::DataType_t storage = type == CUDNN_DATA_HALF ? fe::DataType_t::HALF :
        type == CUDNN_DATA_BFLOAT16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::FLOAT;
    fe::graph::Graph graph;
    graph.set_io_data_type(storage)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    const std::vector<int64_t> output_dims{1, C, OH, OW}, output_strides{8, 1, 4, 2};
    auto x = graph.tensor(fe::graph::Tensor_attributes().set_name("image")
        .set_dim({1, C, H, W}).set_stride({span, 1, 10, 2}));
    auto [pool, index] = graph.resample(
        x, fe::graph::Resample_attributes().set_generate_index(max_pool)
            .set_resampling_mode(mode)
            .set_padding_mode(max_pool ? fe::PaddingMode_t::NEG_INF_PAD : fe::PaddingMode_t::ZERO_PAD)
            .set_window({2, 2}).set_stride({2, 2}).set_pre_padding({1, 0}).set_post_padding({0, 0}));
    pool->set_dim(output_dims).set_stride(output_strides);
    if (max_pool)
        index->set_output(true).set_data_type(fe::DataType_t::INT8)
             .set_dim(output_dims).set_stride(output_strides);
    auto y = pool;
    if (!narrow) {
        y = graph.pointwise(pool, fe::graph::Pointwise_attributes().set_mode(fe::PointwiseMode_t::RELU_FWD));
        y->set_dim(output_dims).set_stride({8, 4, 2, 1});
    }
    y->set_output(true).set_data_type(storage);
    check(graph.validate());
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if ((!narrow && workspace_bytes <= 0) || (narrow && workspace_bytes != 0))
        throw std::runtime_error("unexpected Resample workspace");

    std::array<float, span> input{};
    std::array<float, C * OH * OW> actual{};
    std::array<int8_t, C * OH * OW> winners{};
    for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w)
            for (int c = 0; c < C; ++c)
                input[h * 10 + w * 2 + c] = static_cast<float>((7 * h + 3 * w) % 5 + c * 4 - 5);
    std::array<uint16_t, span> packed_input{};
    std::array<uint16_t, C * OH * OW> packed_output{};
    if (narrow) {
        for (size_t i = 0; i < input.size(); ++i) {
            packed_input[i] = cudnn_test_encode16(type, input[i] + 0.0013f);
            input[i] = cudnn_test_decode16(type, packed_input[i]);
        }
    }
    const size_t input_bytes = narrow ? sizeof(packed_input) : sizeof(input);
    const size_t output_bytes = narrow ? sizeof(packed_output) : sizeof(actual);
    Buffer d_input(input_bytes), d_output(output_bytes);
    Buffer d_index(max_pool ? sizeof(winners) : 0), workspace(static_cast<size_t>(workspace_bytes));
    const void *upload = narrow ? static_cast<const void *>(packed_input.data()) : input.data();
    check(cudaMemcpy(d_input.ptr, upload, input_bytes, cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, d_input.ptr}, {y, d_output.ptr}};
    if (max_pool) bindings.emplace(index, d_index.ptr);
    check(graph.execute(handle.value, bindings, workspace.ptr));
    void *download = narrow ? static_cast<void *>(packed_output.data()) : actual.data();
    check(cudaMemcpy(download, d_output.ptr, output_bytes, cudaMemcpyDeviceToHost));
    if (max_pool)
        check(cudaMemcpy(winners.data(), d_index.ptr, sizeof(winners), cudaMemcpyDeviceToHost));

    for (int oh = 0; oh < OH; ++oh)
        for (int ow = 0; ow < OW; ++ow)
            for (int c = 0; c < C; ++c) {
                float maximum = -INFINITY;
                int winner = -1, count = 0;
                double sum = 0;
                for (int kh = 0; kh < 2; ++kh)
                    for (int kw = 0; kw < 2; ++kw) {
                        const int ih = oh * 2 - 1 + kh, iw = ow * 2 + kw;
                        if (ih < 0 || ih >= H || iw >= W) continue;
                        const float value = input[ih * 10 + iw * 2 + c];
                        if (value > maximum) {
                            winner = kh * 2 + kw;
                            maximum = value;
                        }
                        sum += value;
                        count++;
                    }
                const int divisor = mode == fe::ResampleMode_t::AVGPOOL_INCLUDE_PADDING ? 4 : count;
                const double expected = max_pool ? static_cast<double>(maximum) : sum / divisor;
                const int output_offset = c * 4 + oh * 2 + ow;
                const int index_offset = oh * 4 + ow * 2 + c;
                const bool matches = narrow
                    ? packed_output[index_offset] == cudnn_test_encode16(type, static_cast<float>(expected))
                    : std::fabs(actual[output_offset] - std::max(0.0, expected)) <= 1e-6;
                if (!matches || (max_pool && winners[index_offset] != winner))
                    throw std::runtime_error("cuDNN Frontend resample disagrees with CPU oracle");
            }
    const char *format = type == CUDNN_DATA_HALF ? "FP16" :
                         type == CUDNN_DATA_BFLOAT16 ? "BF16" : "FP32";
    std::printf("PASS cuDNN Frontend Resample %s mode %d%s, eight outputs%s\n",
                format, static_cast<int>(mode), narrow ? "" : " + ReLU",
                max_pool ? " and eight max indices" : "");
}

void run_resample_volume(Handle &handle, cudnnDataType_t type,
                         cudnn_frontend::ResampleMode_t mode) {
    namespace fe = cudnn_frontend;
    constexpr int C = 2, D = 3, H = 3, W = 4, OH = 2, OW = 2;
    constexpr int input_span = 3 * 36, output_span = D * OH * OW * C;
    const bool narrow = type != CUDNN_DATA_FLOAT;
    const bool max_pool = mode == fe::ResampleMode_t::MAXPOOL;
    const auto storage = type == CUDNN_DATA_HALF ? fe::DataType_t::HALF :
        type == CUDNN_DATA_BFLOAT16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::FLOAT;
    fe::graph::Graph graph;
    graph.set_io_data_type(storage).set_compute_data_type(fe::DataType_t::FLOAT);
    auto x = graph.tensor(fe::graph::Tensor_attributes().set_name("input_volume")
        .set_dim({1, C, D, H, W}).set_stride({input_span, 1, 36, 10, 2}));
    auto [y, indices] = graph.resample(
        x, fe::graph::Resample_attributes().set_generate_index(max_pool)
            .set_resampling_mode(mode)
            .set_padding_mode(max_pool ? fe::PaddingMode_t::NEG_INF_PAD : fe::PaddingMode_t::ZERO_PAD)
            .set_window({2, 2, 2}).set_stride({1, 2, 2})
            .set_pre_padding({1, 1, 0}).set_post_padding({0, 0, 0}));
    y->set_output(true);
    if (max_pool)
        indices->set_output(true).set_data_type(fe::DataType_t::INT8);
    check(graph.validate());
    if (y->get_dim() != std::vector<int64_t>{1, C, D, OH, OW} ||
        y->get_stride() != std::vector<int64_t>{output_span, 1, OH * OW * C, OW * C, C})
        throw std::runtime_error("unexpected inferred volumetric Resample layout");
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes != 0)
        throw std::runtime_error("unexpected volumetric Resample workspace");

    std::array<float, input_span> input{};
    std::array<float, output_span> output{};
    std::array<int8_t, output_span> index_values{};
    std::array<uint16_t, input_span> input16{};
    std::array<uint16_t, output_span> output16{};
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>((i * 3) % 13) - 6);
        if (narrow)
            input16[i] = cudnn_test_encode16(type, input[i]);
    }
    const size_t input_bytes = narrow ? sizeof(input16) : sizeof(input);
    const size_t output_bytes = narrow ? sizeof(output16) : sizeof(output);
    Buffer d_input(input_bytes), d_output(output_bytes);
    Buffer d_index(max_pool ? sizeof(index_values) : 0);
    const void *upload = narrow ? static_cast<const void *>(input16.data()) : input.data();
    check(cudaMemcpy(d_input.ptr, upload, input_bytes, cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, d_input.ptr}, {y, d_output.ptr}};
    if (max_pool)
        bindings.emplace(indices, d_index.ptr);
    check(graph.execute(handle.value, bindings, nullptr));
    void *download = narrow ? static_cast<void *>(output16.data()) : output.data();
    check(cudaMemcpy(download, d_output.ptr, output_bytes, cudaMemcpyDeviceToHost));
    if (max_pool)
        check(cudaMemcpy(index_values.data(), d_index.ptr, sizeof(index_values), cudaMemcpyDeviceToHost));

    for (int d = 0; d < D; ++d)
        for (int h = 0; h < OH; ++h)
            for (int w = 0; w < OW; ++w)
                for (int c = 0; c < C; ++c) {
                    float maximum = -INFINITY;
                    int winner = -1, count = 0;
                    double sum = 0;
                    for (int kd = 0; kd < 2; ++kd)
                        for (int kh = 0; kh < 2; ++kh)
                            for (int kw = 0; kw < 2; ++kw) {
                                const int id = d + kd - 1, ih = h * 2 + kh - 1, iw = w * 2 + kw;
                                if (id < 0 || ih < 0)
                                    continue;
                                const float value = input[id * 36 + ih * 10 + iw * 2 + c];
                                if (value > maximum) {
                                    winner = (kd * 2 + kh) * 2 + kw;
                                    maximum = value;
                                }
                                sum += value;
                                ++count;
                            }
                    const int divisor = mode == fe::ResampleMode_t::AVGPOOL_INCLUDE_PADDING ? 8 : count;
                    const float expected = max_pool ? maximum : static_cast<float>(sum / divisor);
                    const int offset = ((d * OH + h) * OW + w) * C + c;
                    const bool matches = narrow
                        ? output16[offset] == cudnn_test_encode16(type, expected)
                        : std::fabs(output[offset] - expected) <= 1e-6f;
                    if (!matches || (max_pool && index_values[offset] != winner))
                        throw std::runtime_error("cuDNN Frontend volumetric Resample disagrees with CPU oracle");
                }
    const char *format = type == CUDNN_DATA_HALF ? "FP16" :
                         type == CUDNN_DATA_BFLOAT16 ? "BF16" : "FP32";
    std::printf("PASS cuDNN Frontend 3D Resample %s mode %d, %d outputs%s\n",
                format, static_cast<int>(mode), output_span, max_pool ? " and 24 indices" : "");
}

void run_low_precision_reduction(cudnnDataType_t storage_type,
                                cudnn_frontend::ReductionMode_t mode,
                                bool virtual_output) {
    namespace fe = cudnn_frontend;
    Replay replay;
    Handle handle;
    check(cudnnSetStream(handle.value, replay.stream));
    const auto frontend_type = storage_type == CUDNN_DATA_HALF
        ? fe::DataType_t::HALF : fe::DataType_t::BFLOAT16;
    constexpr int batch = 2;
    constexpr int channels = 3;
    constexpr int height = 2;
    constexpr int width = 4;
    constexpr size_t input_span = 145;
    constexpr size_t output_span = 65;
    const std::vector<int64_t> input_dimensions{batch, channels, height, width};
    const std::vector<int64_t> input_strides{80, 24, 10, 2};
    const std::vector<int64_t> reduced_dimensions{batch, 1, height, width};
    const std::vector<int64_t> reduced_strides{48, 48, 10, 2};

    fe::graph::Graph graph;
    graph.set_io_data_type(frontend_type)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    auto x = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("reduction_x")
        .set_dim(input_dimensions)
        .set_stride(input_strides)
        .set_data_type(frontend_type));
    auto reduced = graph.reduction(x,
        fe::graph::Reduction_attributes()
            .set_name("reduction")
            .set_mode(mode)
            .set_compute_data_type(fe::DataType_t::FLOAT));
    reduced->set_is_virtual(virtual_output)
            .set_dim(reduced_dimensions)
            .set_stride(reduced_strides)
            .set_data_type(fe::DataType_t::FLOAT);
    auto y = virtual_output
        ? graph.pointwise(reduced,
            fe::graph::Pointwise_attributes()
                .set_name("reduction_identity")
                .set_mode(fe::PointwiseMode_t::IDENTITY)
                .set_compute_data_type(fe::DataType_t::FLOAT))
        : reduced;
    y->set_output(true)
     .set_dim(reduced_dimensions)
     .set_stride(reduced_strides)
     .set_data_type(fe::DataType_t::FLOAT);

    check(graph.validate());
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if ((virtual_output && workspace_bytes <= 0) ||
        (!virtual_output && workspace_bytes != 0))
        throw std::runtime_error("unexpected workspace for Frontend reduction graph");

    const uint16_t sentinel = cudnn_test_encode16(storage_type, -19.25f);
    std::vector<uint16_t> input(input_span, sentinel);
    constexpr float output_sentinel = -19.25f;
    std::vector<float> output(output_span, output_sentinel);
    std::vector<bool> output_element(output_span, false);
    for (int b = 0; b < batch; ++b)
        for (int c = 0; c < channels; ++c)
            for (int h = 0; h < height; ++h)
                for (int w = 0; w < width; ++w) {
                    const size_t offset = static_cast<size_t>(b) * 80 +
                        static_cast<size_t>(c) * 24 +
                        static_cast<size_t>(h) * 10 +
                        static_cast<size_t>(w) * 2;
                    const float value = static_cast<float>(b * 7 - c * 3 + h * 2 + w) * 0.137f;
                    input[offset] = cudnn_test_encode16(storage_type, value);
                }

    Buffer dx(input.size() * sizeof(uint16_t));
    Buffer dy(output.size() * sizeof(float));
    Buffer workspace(static_cast<size_t>(workspace_bytes));
    check(cudaMemcpy(dx.ptr, input.data(), input.size() * sizeof(uint16_t),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(dy.ptr, output.data(), output.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, dx.ptr}, {y, dy.ptr}};
    check(graph.execute(handle.value, bindings, workspace.ptr));
    const auto verify_output = [&] {
        check(cudaStreamSynchronize(replay.stream));
        check(cudaMemcpy(output.data(), dy.ptr, output.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));

        for (int b = 0; b < batch; ++b)
            for (int h = 0; h < height; ++h)
                for (int w = 0; w < width; ++w) {
                    float expected = mode == fe::ReductionMode_t::MAX ? -INFINITY :
                                     mode == fe::ReductionMode_t::MIN ? INFINITY :
                                     mode == fe::ReductionMode_t::MUL ? 1.0f : 0.0f;
                    for (int c = 0; c < channels; ++c) {
                        const size_t input_offset = static_cast<size_t>(b) * 80 +
                            static_cast<size_t>(c) * 24 +
                            static_cast<size_t>(h) * 10 +
                            static_cast<size_t>(w) * 2;
                        const float source = cudnn_test_decode16(storage_type, input[input_offset]);
                        switch (mode) {
                        case fe::ReductionMode_t::ADD:
                            expected += source;
                            break;
                        case fe::ReductionMode_t::MIN:
                            expected = std::min(expected, source);
                            break;
                        case fe::ReductionMode_t::MAX:
                            expected = std::max(expected, source);
                            break;
                        case fe::ReductionMode_t::MUL:
                            expected *= source;
                            break;
                        default:
                            throw std::runtime_error("CPU oracle does not cover this reduction mode");
                        }
                    }
                    const size_t output_offset = static_cast<size_t>(b) * 48 +
                        static_cast<size_t>(h) * 10 +
                        static_cast<size_t>(w) * 2;
                    output_element[output_offset] = true;
                    if (!(std::fabs(output[output_offset] - expected) <= 1e-6f))
                        throw std::runtime_error("cuDNN Frontend FP32 reduction output disagrees with CPU oracle");
                }
        for (size_t offset = 0; offset < output.size(); ++offset)
            if (!output_element[offset] && output[offset] != output_sentinel)
                throw std::runtime_error("cuDNN Frontend reduction overwrote a pitched output hole");
    };
    verify_output();

    check(cudaStreamBeginCapture(replay.stream, cudaStreamCaptureModeThreadLocal));
    check(graph.execute(handle.value, bindings, workspace.ptr));
    check(cudaStreamEndCapture(replay.stream, &replay.graph));
    check(cudaGraphInstantiate(&replay.executable, replay.graph, 0));
    for (uint16_t &value : input)
        value ^= UINT16_C(0x8000);
    std::fill(output.begin(), output.end(), output_sentinel);
    check(cudaMemcpy(dx.ptr, input.data(), input.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dy.ptr, output.data(), output.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaGraphLaunch(replay.executable, replay.stream));
    verify_output();

    const char *mode_name = mode == fe::ReductionMode_t::ADD ? "ADD" :
                            mode == fe::ReductionMode_t::MUL ? "MUL" :
                            mode == fe::ReductionMode_t::MIN ? "MIN" : "MAX";
    std::printf("PASS cuDNN Frontend %s input -> FP32 %s reduction (%s output), pitched strides, %d values and guards, replay, %lld workspace bytes\n",
                storage_type == CUDNN_DATA_HALF ? "FP16" : "BF16",
                mode_name,
                virtual_output ? "virtual" : "external",
                batch * height * width, static_cast<long long>(workspace_bytes));
}

void verify_reduction_descriptor_validation() {
    cudnnBackendDescriptor_t raw = nullptr;
    check(cudnnBackendCreateDescriptor(CUDNN_BACKEND_REDUCTION_DESCRIPTOR, &raw));
    const std::unique_ptr<void, decltype(&cudnnBackendDestroyDescriptor)> descriptor(
        raw, cudnnBackendDestroyDescriptor);
    const cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    check(cudnnBackendSetAttribute(raw, CUDNN_ATTR_REDUCTION_COMP_TYPE,
                                  CUDNN_TYPE_DATA_TYPE, 1, &compute_type));
    cudnnReduceTensorOp_t operation = CUDNN_REDUCE_TENSOR_AMAX;
    check(cudnnBackendSetAttribute(raw, CUDNN_ATTR_REDUCTION_OPERATOR,
                                  CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, 1, &operation));
    if (cudnnBackendFinalize(raw) != CUDNN_STATUS_NOT_SUPPORTED)
        throw std::runtime_error("Backend reduction finalized an unsupported operator");
    operation = CUDNN_REDUCE_TENSOR_MUL;
    check(cudnnBackendSetAttribute(raw, CUDNN_ATTR_REDUCTION_OPERATOR,
                                  CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, 1, &operation));
    check(cudnnBackendFinalize(raw));
    std::puts("PASS cuDNN Backend reduction descriptor rejects AMAX and finalizes MUL after correction");
}

void run() {
    open_libraries();
    Handle handle;
    verify_reduction_descriptor_validation();
    run_convolution(handle);
    run_pointwise_arithmetic(handle);
    run_convolution_gradients(handle, CUDNN_DATA_HALF);
    run_convolution_gradients(handle, CUDNN_DATA_BFLOAT16);
    run_convolution_gradients(handle, CUDNN_DATA_HALF, true);
    run_convolution_gradients(handle, CUDNN_DATA_BFLOAT16, true);
    for (const auto type : {CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16})
        for (bool volume : {false, true}) {
            run_convolution_gradients<float>(handle, type, volume);
            run_mixed_convolution_bias_relu(type, volume);
        }
    run_resample(handle, cudnn_frontend::ResampleMode_t::MAXPOOL);
    run_resample(handle, cudnn_frontend::ResampleMode_t::AVGPOOL_INCLUDE_PADDING);
    run_resample(handle, cudnn_frontend::ResampleMode_t::AVGPOOL_EXCLUDE_PADDING);
    for (const auto type : {CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16}) {
        run_resample(handle, cudnn_frontend::ResampleMode_t::MAXPOOL, type);
        run_resample(handle, cudnn_frontend::ResampleMode_t::AVGPOOL_INCLUDE_PADDING, type);
        run_resample(handle, cudnn_frontend::ResampleMode_t::AVGPOOL_EXCLUDE_PADDING, type);
    }
    for (const auto type : {CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16}) {
        run_resample_volume(handle, type, cudnn_frontend::ResampleMode_t::MAXPOOL);
        run_resample_volume(handle, type, cudnn_frontend::ResampleMode_t::AVGPOOL_INCLUDE_PADDING);
        run_resample_volume(handle, type, cudnn_frontend::ResampleMode_t::AVGPOOL_EXCLUDE_PADDING);
    }
    run_batched_projection(handle);
    run_batchnorm_inference(handle, true);
    run_batchnorm_inference(handle, false);
    run_batchnorm_training(handle, true);
    run_batchnorm_training(handle, false);
    for (const auto type : {CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16}) {
        run_low_precision_reduction(type, cudnn_frontend::ReductionMode_t::ADD, false);
        run_low_precision_reduction(type, cudnn_frontend::ReductionMode_t::MAX, true);
        run_low_precision_reduction(type, cudnn_frontend::ReductionMode_t::MIN, false);
        run_low_precision_reduction(type, cudnn_frontend::ReductionMode_t::MIN, true);
        run_low_precision_reduction(type, cudnn_frontend::ReductionMode_t::MUL, false);
        run_low_precision_reduction(type, cudnn_frontend::ReductionMode_t::MUL, true);
    }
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
