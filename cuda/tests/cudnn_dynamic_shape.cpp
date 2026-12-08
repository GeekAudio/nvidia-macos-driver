// Dynamic-shape override acceptance fixture for NVIDIA cuDNN Frontend v1.33.
// Build against the official Frontend, cuDNN, and CUDA headers.

#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <dlfcn.h>

#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cudnn_frontend {
void *cudnn_dlhandle = nullptr;
}

namespace {
namespace fe = cudnn_frontend;
namespace fg = cudnn_frontend::graph;

constexpr int64_t kUidA = 2101;
constexpr int64_t kUidB = 2103;
constexpr int64_t kUidProduct = 2107;
constexpr int64_t kUidBias = 2111;
constexpr int64_t kUidAdded = 2113;
constexpr int64_t kUidOutput = 2117;
constexpr size_t kGuardElements = 4;
constexpr float kGuardValue = 2167.5f;
constexpr float kPaddingSentinel = -871.25f;

void check(cudaError_t status, const char *where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

void check(cudnnStatus_t status, const char *where) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string(where) + ": " + cudnnGetErrorString(status));
}

void check(fe::error_t status, const char *where) {
    if (status.is_bad())
        throw std::runtime_error(std::string(where) + ": " + status.get_message());
}

struct Handle {
    cudnnHandle_t value{};
    Handle() { check(cudnnCreate(&value), "cudnnCreate"); }
    ~Handle() { if (value) (void)cudnnDestroy(value); }
    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;
};

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~Stream() { if (value) (void)cudaStreamDestroy(value); }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
};

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreateWithFlags(&value, cudaEventDisableTiming), "cudaEventCreate"); }
    ~Event() { if (value) (void)cudaEventDestroy(value); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
};

struct BackendDescriptor {
    cudnnBackendDescriptor_t value{};
    explicit BackendDescriptor(cudnnBackendDescriptorType_t type) {
        check(cudnnBackendCreateDescriptor(type, &value), "create backend descriptor");
    }
    ~BackendDescriptor() { if (value) (void)cudnnBackendDestroyDescriptor(value); }
    BackendDescriptor(const BackendDescriptor &) = delete;
    BackendDescriptor &operator=(const BackendDescriptor &) = delete;
};

struct DeviceBuffer {
    void *value{};
    size_t bytes{};
    explicit DeviceBuffer(size_t size) : bytes(size) {
        if (bytes) check(cudaMalloc(&value, bytes), "cudaMalloc");
    }
    ~DeviceBuffer() { if (value) (void)cudaFree(value); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

struct CapturedCudaGraph {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    ~CapturedCudaGraph() {
        if (executable) (void)cudaGraphExecDestroy(executable);
        if (graph) (void)cudaGraphDestroy(graph);
    }
    CapturedCudaGraph(const CapturedCudaGraph &) = delete;
    CapturedCudaGraph &operator=(const CapturedCudaGraph &) = delete;
    CapturedCudaGraph() = default;
};

struct Geometry {
    int64_t m;
    int64_t k;
    int64_t n;
    int64_t a_row_stride;
    int64_t b_row_stride;
    int64_t y_row_stride;

    std::vector<int64_t> a_dims() const { return {1, 1, m, k}; }
    std::vector<int64_t> b_dims() const { return {1, 1, k, n}; }
    std::vector<int64_t> y_dims() const { return {1, 1, m, n}; }
    std::vector<int64_t> bias_dims() const { return {1, 1, 1, n}; }
    std::vector<int64_t> a_strides() const {
        return {m * a_row_stride, m * a_row_stride, a_row_stride, 1};
    }
    std::vector<int64_t> b_strides() const {
        return {k * b_row_stride, k * b_row_stride, b_row_stride, 1};
    }
    std::vector<int64_t> y_strides() const {
        return {m * y_row_stride, m * y_row_stride, y_row_stride, 1};
    }
    std::vector<int64_t> bias_strides() const { return {n, n, n, 1}; }
    size_t a_span() const { return static_cast<size_t>((m - 1) * a_row_stride + k); }
    size_t b_span() const { return static_cast<size_t>((k - 1) * b_row_stride + n); }
    size_t y_span() const { return static_cast<size_t>((m - 1) * y_row_stride + n); }
};

struct GuardedFloats {
    std::vector<float> values;
    size_t span;

    GuardedFloats(size_t span_, float fill) : values(span_ + 2 * kGuardElements, fill), span(span_) {
        std::fill(values.begin(), values.begin() + kGuardElements, kGuardValue);
        std::fill(values.end() - kGuardElements, values.end(), kGuardValue);
    }

    float *logical() { return values.data() + kGuardElements; }
    const float *logical() const { return values.data() + kGuardElements; }
    size_t bytes() const { return values.size() * sizeof(float); }
};

size_t offset_2d(int64_t row, int64_t column, int64_t row_stride) {
    return static_cast<size_t>(row * row_stride + column);
}

float pattern_value(size_t index, unsigned seed) {
    const int value = static_cast<int>((index * 7u + seed * 5u) % 19u) - 9;
    return static_cast<float>(value) * 0.125f;
}

std::vector<int64_t> override_uids() {
    // Include graph inputs, both virtual intermediates, bias and external output.
    return {kUidA, kUidB, kUidProduct, kUidBias, kUidAdded, kUidOutput};
}

void make_overrides(const Geometry &g,
                    std::vector<int64_t> &uids,
                    std::vector<std::vector<int64_t>> &shapes,
                    std::vector<std::vector<int64_t>> &strides) {
    uids = override_uids();
    const auto a_dims = g.a_dims();
    const auto b_dims = g.b_dims();
    const auto y_dims = g.y_dims();
    const auto bias_dims = g.bias_dims();
    const auto a_strides = g.a_strides();
    const auto b_strides = g.b_strides();
    const auto y_strides = g.y_strides();
    const auto bias_strides = g.bias_strides();
    shapes = {a_dims, b_dims, y_dims, bias_dims, y_dims, y_dims};
    strides = {a_strides, b_strides, y_strides, bias_strides, y_strides, y_strides};
}

void initialize_case(const Geometry &g,
                     GuardedFloats &a,
                     GuardedFloats &b,
                     GuardedFloats &bias,
                     GuardedFloats &expected,
                     std::vector<bool> &logical_output) {
    for (int64_t row = 0; row < g.m; ++row) {
        for (int64_t k = 0; k < g.k; ++k)
            a.logical()[offset_2d(row, k, g.a_row_stride)] =
                pattern_value(static_cast<size_t>(row * g.k + k), 11u);
    }
    for (int64_t k = 0; k < g.k; ++k) {
        for (int64_t column = 0; column < g.n; ++column)
            b.logical()[offset_2d(k, column, g.b_row_stride)] =
                pattern_value(static_cast<size_t>(k * g.n + column), 17u);
    }
    for (int64_t column = 0; column < g.n; ++column)
        bias.logical()[static_cast<size_t>(column)] =
            column % 2 == 0 ? -0.375f : 0.5f;

    logical_output.assign(g.y_span(), false);
    for (int64_t row = 0; row < g.m; ++row) {
        for (int64_t column = 0; column < g.n; ++column) {
            float sum = 0.0f;
            for (int64_t k = 0; k < g.k; ++k)
                sum += a.logical()[offset_2d(row, k, g.a_row_stride)] *
                       b.logical()[offset_2d(k, column, g.b_row_stride)];
            const float value = std::max(0.0f, sum + bias.logical()[static_cast<size_t>(column)]);
            const size_t out_offset = offset_2d(row, column, g.y_row_stride);
            expected.logical()[out_offset] = value;
            logical_output[out_offset] = true;
        }
    }
}

void verify_storage(const std::vector<float> &actual,
                    const GuardedFloats &expected,
                    const std::vector<bool> *logical,
                    const char *name) {
    if (actual.size() != expected.values.size())
        throw std::runtime_error(std::string(name) + ": storage size changed");
    for (size_t i = 0; i < kGuardElements; ++i) {
        if (actual[i] != kGuardValue || actual[actual.size() - 1 - i] != kGuardValue)
            throw std::runtime_error(std::string(name) + ": guard was overwritten");
    }
    for (size_t i = 0; i < expected.span; ++i) {
        const float got = actual[kGuardElements + i];
        if (logical && !(*logical)[i]) {
            if (got != kPaddingSentinel)
                throw std::runtime_error(std::string(name) + ": row padding was overwritten");
            continue;
        }
        const float want = expected.values[kGuardElements + i];
        const float tolerance = 2.0e-4f + 2.0e-4f * std::fabs(want);
        if (!std::isfinite(got) || std::fabs(got - want) > tolerance)
            throw std::runtime_error(std::string(name) + ": CPU reference mismatch");
    }
}

void verify_untouched(const DeviceBuffer &device_output,
                      const GuardedFloats &initial_output,
                      const char *label) {
    std::vector<float> actual(initial_output.values.size());
    check(cudaMemcpy(actual.data(), device_output.value, initial_output.bytes(),
                     cudaMemcpyDeviceToHost), "copy rejected output");
    if (actual != initial_output.values)
        throw std::runtime_error(std::string(label) + ": rejected execution changed output");
}

void upload(const DeviceBuffer &device, const GuardedFloats &host, const char *label) {
    check(cudaMemcpy(device.value, host.values.data(), host.bytes(), cudaMemcpyHostToDevice), label);
}

void download(const DeviceBuffer &device, std::vector<float> &host, size_t bytes, const char *label) {
    check(cudaMemcpy(host.data(), device.value, bytes, cudaMemcpyDeviceToHost), label);
}

int64_t run_case(fe::graph::Graph &graph,
                 cudnnHandle_t handle,
                 cudaStream_t stream,
                 const std::shared_ptr<fg::Tensor_attributes> &a_tensor,
                 const std::shared_ptr<fg::Tensor_attributes> &b_tensor,
                 const std::shared_ptr<fg::Tensor_attributes> &bias_tensor,
                 const std::shared_ptr<fg::Tensor_attributes> &y_tensor,
                 const Geometry &g,
                 const char *label,
                 bool use_overrides,
                 bool run_cuda_graph_replay,
                 bool run_negative_cases) {
    GuardedFloats host_a(g.a_span(), kPaddingSentinel);
    GuardedFloats host_b(g.b_span(), kPaddingSentinel);
    GuardedFloats host_bias(static_cast<size_t>(g.n), kPaddingSentinel);
    GuardedFloats host_output(g.y_span(), kPaddingSentinel);
    GuardedFloats expected(g.y_span(), kPaddingSentinel);
    std::vector<bool> logical_output;
    initialize_case(g, host_a, host_b, host_bias, expected, logical_output);

    DeviceBuffer device_a(host_a.bytes());
    DeviceBuffer device_b(host_b.bytes());
    DeviceBuffer device_bias(host_bias.bytes());
    DeviceBuffer device_output(host_output.bytes());
    upload(device_a, host_a, "upload A");
    upload(device_b, host_b, "upload B");
    upload(device_bias, host_bias, "upload bias");
    upload(device_output, host_output, "initialize output");

    auto *a_ptr = static_cast<float *>(device_a.value) + kGuardElements;
    auto *b_ptr = static_cast<float *>(device_b.value) + kGuardElements;
    auto *bias_ptr = static_cast<float *>(device_bias.value) + kGuardElements;
    auto *y_ptr = static_cast<float *>(device_output.value) + kGuardElements;
    std::unordered_map<std::shared_ptr<fg::Tensor_attributes>, void *> bindings{
        {a_tensor, a_ptr}, {b_tensor, b_ptr}, {bias_tensor, bias_ptr}, {y_tensor, y_ptr}};
    std::unordered_map<int64_t, void *> uid_bindings{
        {kUidA, a_ptr}, {kUidB, b_ptr}, {kUidBias, bias_ptr}, {kUidOutput, y_ptr}};

    std::vector<int64_t> uids;
    std::vector<std::vector<int64_t>> shapes;
    std::vector<std::vector<int64_t>> strides;
    make_overrides(g, uids, shapes, strides);
    int64_t workspace_bytes = 0;
    if (use_overrides)
        check(graph.get_workspace_size(handle, workspace_bytes, uids, shapes, strides),
              "runtime workspace query");
    else
        check(graph.get_workspace_size(workspace_bytes), "base workspace query");
    if (workspace_bytes <= 0)
        throw std::runtime_error(std::string(label) + ": virtual tensors did not require workspace");
    DeviceBuffer workspace(static_cast<size_t>(workspace_bytes));

    if (use_overrides)
        check(graph.execute(handle, uid_bindings, workspace.value, uids, shapes, strides),
              "execute dynamic matmul + bias + ReLU");
    else
        check(graph.execute(handle, bindings, workspace.value),
              "execute declared-shape matmul + bias + ReLU");
    check(cudaStreamSynchronize(stream), "synchronize positive execution");

    std::vector<float> actual_output(host_output.values.size());
    std::vector<float> actual_a(host_a.values.size());
    std::vector<float> actual_b(host_b.values.size());
    std::vector<float> actual_bias(host_bias.values.size());
    download(device_output, actual_output, host_output.bytes(), "read output");
    download(device_a, actual_a, host_a.bytes(), "read A guards");
    download(device_b, actual_b, host_b.bytes(), "read B guards");
    download(device_bias, actual_bias, host_bias.bytes(), "read bias guards");
    verify_storage(actual_output, expected, &logical_output, "output");
    if (actual_a != host_a.values || actual_b != host_b.values || actual_bias != host_bias.values)
        throw std::runtime_error(std::string(label) + ": input guard or padding was modified");

    std::printf("PASS %s: %lldx%lldx%lld, pitches A/B/Y=%lld/%lld/%lld, "
                "max-shape plan reused, %lld workspace bytes\n",
                label, static_cast<long long>(g.m), static_cast<long long>(g.k),
                static_cast<long long>(g.n), static_cast<long long>(g.a_row_stride),
                static_cast<long long>(g.b_row_stride), static_cast<long long>(g.y_row_stride),
                static_cast<long long>(workspace_bytes));

    if (run_cuda_graph_replay) {
        if (!use_overrides)
            throw std::runtime_error("CUDA Graph replay case must use runtime overrides");

        CapturedCudaGraph captured;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              "begin dynamic-shape CUDA Graph capture");
        auto capture_execution =
            graph.execute(handle, uid_bindings, workspace.value, uids, shapes, strides);
        const cudaError_t end_capture = cudaStreamEndCapture(stream, &captured.graph);
        if (capture_execution.is_bad())
            throw std::runtime_error("capture dynamic override execution: " + capture_execution.get_message());
        check(end_capture, "end dynamic-shape CUDA Graph capture");
        check(cudaGraphInstantiate(&captured.executable, captured.graph, 0),
              "instantiate dynamic-shape CUDA Graph");

        size_t node_count = 0;
        check(cudaGraphGetNodes(captured.graph, nullptr, &node_count),
              "query dynamic-shape CUDA Graph nodes");
        if (node_count == 0)
            throw std::runtime_error("dynamic override capture produced an empty CUDA Graph");

        upload(device_output, host_output, "reset output before CUDA Graph replay");
        check(cudaGraphLaunch(captured.executable, stream), "launch dynamic-shape CUDA Graph");
        check(cudaStreamSynchronize(stream), "synchronize dynamic-shape CUDA Graph replay");
        std::vector<float> replayed_output(host_output.values.size());
        download(device_output, replayed_output, host_output.bytes(), "read CUDA Graph replay output");
        verify_storage(replayed_output, expected, &logical_output, "CUDA Graph replay output");
        std::printf("PASS %s: captured and replayed %zu CUDA Graph nodes\n", label, node_count);

        GuardedFloats zero_a = host_a;
        GuardedFloats expected_zero_a = expected;
        for (int64_t row = 0; row < g.m; ++row) {
            for (int64_t k = 0; k < g.k; ++k)
                zero_a.logical()[offset_2d(row, k, g.a_row_stride)] = 0.0f;
            for (int64_t col = 0; col < g.n; ++col)
                expected_zero_a.logical()[offset_2d(row, col, g.y_row_stride)] =
                    std::max(0.0f, host_bias.logical()[col]);
        }
        if (expected_zero_a.values == expected.values)
            throw std::runtime_error("changed-input oracle matched the first replay");

        Stream producer;
        Event input_ready;
        DeviceBuffer updated_a(zero_a.bytes());
        upload(updated_a, zero_a, "upload replacement A");
        upload(device_output, host_output, "reset output before second CUDA Graph replay");
        check(cudaMemcpyAsync(device_a.value, updated_a.value, zero_a.bytes(),
                              cudaMemcpyDeviceToDevice, producer.value),
              "replace captured graph input on producer stream");
        check(cudaEventRecord(input_ready.value, producer.value), "record replacement input");
        check(cudaStreamWaitEvent(stream, input_ready.value, 0), "wait for replacement input");
        check(cudaGraphLaunch(captured.executable, stream), "replay CUDA Graph with updated input");
        check(cudaStreamSynchronize(stream), "synchronize second CUDA Graph replay");
        download(device_output, replayed_output, host_output.bytes(), "read updated CUDA Graph output");
        verify_storage(replayed_output, expected_zero_a, &logical_output, "updated CUDA Graph output");
        upload(device_a, host_a, "restore A before further checks");
        std::printf("PASS %s: second CUDA Graph replay observes event-ordered input update\n", label);
    }

    if (!run_negative_cases)
        return workspace_bytes;

    const auto reset_output = [&] {
        upload(device_output, host_output, "reset rejected-execution output");
    };
    const auto expect_rejected = [&](const std::vector<int64_t> &bad_uids,
                                     const std::vector<std::vector<int64_t>> &bad_shapes,
                                     const std::vector<std::vector<int64_t>> &bad_strides,
                                     const char *negative_label) {
        reset_output();
        const auto status = graph.execute(handle, uid_bindings, workspace.value,
                                          bad_uids, bad_shapes, bad_strides);
        if (status.is_good())
            throw std::runtime_error(std::string(negative_label) + ": malformed override was accepted");
        check(cudaStreamSynchronize(stream), "synchronize rejected override");
        verify_untouched(device_output, host_output, negative_label);
        std::printf("PASS %s rejected before output write\n", negative_label);
    };

    auto unknown_uids = uids;
    auto unknown_shapes = shapes;
    auto unknown_strides = strides;
    unknown_uids.push_back(999999);
    unknown_shapes.push_back({1, 1, 1, 1});
    unknown_strides.push_back({1, 1, 1, 1});
    expect_rejected(unknown_uids, unknown_shapes, unknown_strides, "unknown override UID");

    auto duplicate_uids = uids;
    auto duplicate_shapes = shapes;
    auto duplicate_strides = strides;
    duplicate_uids.push_back(kUidA);
    duplicate_shapes.push_back(shapes.front());
    duplicate_strides.push_back(strides.front());
    expect_rejected(duplicate_uids, duplicate_shapes, duplicate_strides, "duplicate override UID");

    auto bad_rank_shapes = shapes;
    bad_rank_shapes.front().erase(bad_rank_shapes.front().begin());
    expect_rejected(uids, bad_rank_shapes, strides, "override rank mismatch");

    auto bad_rank_strides = strides;
    bad_rank_strides.front().pop_back();
    expect_rejected(uids, shapes, bad_rank_strides, "override stride rank mismatch");

    reset_output();
    const size_t short_workspace_bytes = static_cast<size_t>(workspace_bytes) - 1u;
    DeviceBuffer short_workspace(short_workspace_bytes);
    const auto short_status = graph.execute(handle, uid_bindings, short_workspace.value,
                                            uids, shapes, strides);
    if (short_status.is_good())
        throw std::runtime_error("undersized workspace was accepted");
    check(cudaStreamSynchronize(stream), "synchronize undersized workspace");
    verify_untouched(device_output, host_output, "undersized workspace");
    std::puts("PASS undersized dynamic workspace rejected before output write");
    return workspace_bytes;
}

void open_libraries() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void *>(&cudaRuntimeGetVersion), &info) ||
        !info.dli_fname || setenv("CUDNN_FRONTEND_CUDART_LIB_NAME", info.dli_fname, 0) != 0)
        throw std::runtime_error("could not select the linked CUDA Runtime library");
    if (!dladdr(reinterpret_cast<const void *>(&cudnnCreate), &info) || !info.dli_fname ||
        !(fe::cudnn_dlhandle = dlopen(info.dli_fname, RTLD_NOW)))
        throw std::runtime_error("could not open the linked cuDNN library");
}

void run_dynamic_shape_acceptance() {
    // The plan is built once at the base shape. Smaller and larger runtime
    // geometries use overrides; the larger case verifies shape-sized workspace
    // growth while retaining the same finalized execution plan.
    const Geometry base{9, 5, 7, 8, 9, 10};
    const Geometry smaller{3, 4, 5, 6, 7, 6};
    const Geometry larger{18, 6, 8, 9, 11, 12};

    Handle handle;
    Stream stream;
    check(cudnnSetStream(handle.value, stream.value), "cudnnSetStream");

    auto cache = std::make_shared<fe::KernelCache>();
    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT)
         .set_dynamic_shape_enabled(true)
         .set_kernel_cache(cache)
         .set_override_shape_enabled(true);

    const auto base_a_dims = base.a_dims();
    const auto base_b_dims = base.b_dims();
    const auto base_y_dims = base.y_dims();
    const auto base_bias_dims = base.bias_dims();
    const auto base_a_strides = base.a_strides();
    const auto base_b_strides = base.b_strides();
    const auto base_y_strides = base.y_strides();
    const auto base_bias_strides = base.bias_strides();

    auto a = graph.tensor(fg::Tensor_attributes()
        .set_name("dynamic_a")
        .set_uid(kUidA)
        .set_dim(base_a_dims)
        .set_stride(base_a_strides)
        .set_data_type(fe::DataType_t::FLOAT));
    auto b = graph.tensor(fg::Tensor_attributes()
        .set_name("dynamic_b")
        .set_uid(kUidB)
        .set_dim(base_b_dims)
        .set_stride(base_b_strides)
        .set_data_type(fe::DataType_t::FLOAT));
    auto bias = graph.tensor(fg::Tensor_attributes()
        .set_name("dynamic_bias")
        .set_uid(kUidBias)
        .set_dim(base_bias_dims)
        .set_stride(base_bias_strides)
        .set_data_type(fe::DataType_t::FLOAT));

    auto product = graph.matmul(a, b, fg::Matmul_attributes()
        .set_name("dynamic_matmul")
        .set_compute_data_type(fe::DataType_t::FLOAT));
    product->set_uid(kUidProduct)
            .set_is_virtual(true)
            .set_dim(base_y_dims)
            .set_stride(base_y_strides)
            .set_data_type(fe::DataType_t::FLOAT);
    auto added = graph.pointwise(product, bias, fg::Pointwise_attributes()
        .set_name("dynamic_bias_add")
        .set_mode(fe::PointwiseMode_t::ADD));
    added->set_uid(kUidAdded)
         .set_is_virtual(true)
         .set_dim(base_y_dims)
         .set_stride(base_y_strides)
         .set_data_type(fe::DataType_t::FLOAT);
    auto output = graph.pointwise(added, fg::Pointwise_attributes()
        .set_name("dynamic_relu")
        .set_mode(fe::PointwiseMode_t::RELU_FWD));
    output->set_uid(kUidOutput)
          .set_output(true)
          .set_is_virtual(false)
          .set_dim(base_y_dims)
          .set_stride(base_y_strides)
          .set_data_type(fe::DataType_t::FLOAT);

    check(graph.validate(), "validate operation graph");
    check(graph.build_operation_graph(handle.value), "build operation graph");
    check(graph.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}),
          "create execution plans");
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE), "build execution plan");
    int64_t cached_entries = 0;
    int64_t cache_revision = 0;
    check(cache->size(cached_entries), "read mixed plan cache size");
    check(cache->revision(cache_revision), "read mixed plan cache revision");
    if (cached_entries <= 0 || cache_revision <= 0)
        throw std::runtime_error("mixed plan did not cache pointwise kernels");

    const int64_t base_override_workspace = run_case(
        graph, handle.value, stream.value, a, b, bias, output, base,
        "base shape", true, false, true);
    const int64_t smaller_override_workspace = run_case(
        graph, handle.value, stream.value, a, b, bias, output, smaller,
        "smaller shape", true, true, false);
    const int64_t larger_override_workspace = run_case(
        graph, handle.value, stream.value, a, b, bias, output, larger,
        "larger shape", true, false, false);
    const int64_t base_replay_workspace = run_case(
        graph, handle.value, stream.value, a, b, bias, output, base,
        "base shape replay without overrides", false, false, false);
    if (base_override_workspace <= smaller_override_workspace)
        throw std::runtime_error("runtime workspace did not shrink for the smaller override shape");
    if (base_override_workspace != base_replay_workspace)
        throw std::runtime_error("override execution changed the declared-shape workspace");
    if (larger_override_workspace <= base_replay_workspace)
        throw std::runtime_error("runtime workspace did not grow beyond the declared plan for the larger shape");
    int64_t final_revision = 0;
    check(cache->revision(final_revision), "read cache revision after runtime shape overrides");
    if (final_revision != cache_revision)
        throw std::runtime_error("runtime shape override mutated the build-time cache");
    std::puts("PASS mixed cuBLAS and cached pointwise plan replays overrides without mutating cache");
}

struct CacheTestGraph : fg::Graph {
    using fg::Graph::get_operation_graph;
};

void expect_cached_config(const CacheTestGraph &graph, const fe::KernelCache &cache,
                          bool expected) {
    auto op_graph = graph.get_operation_graph()->get_raw_desc();
    BackendDescriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    BackendDescriptor config(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    int64_t engine_index = 0;
    check(cudnnBackendSetAttribute(engine.value, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op_graph),
          "set cache-query engine graph");
    check(cudnnBackendSetAttribute(engine.value, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                                    CUDNN_TYPE_INT64, 1, &engine_index),
          "set cache-query engine index");
    check(cudnnBackendFinalize(engine.value), "finalize cache-query engine");
    check(cudnnBackendSetAttribute(config.value, CUDNN_ATTR_ENGINECFG_ENGINE,
                                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine.value),
          "set cache-query config engine");
    check(cudnnBackendFinalize(config.value), "finalize cache-query config");
    int64_t cached = -1;
    check(cudnnBackendGetAttribute(cache.get_ptr(), CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED,
                                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cached, config.value),
          "query whether config is cached");
    if (cached != (expected ? 1 : 0))
        throw std::runtime_error("unexpected engine cache hit/miss");
}

void run_cached_pointwise(cudnnHandle_t handle, cudaStream_t stream,
                          const std::shared_ptr<fe::KernelCache> &cache,
                          int64_t rows, int64_t columns, int64_t pitch,
                          bool already_cached) {
    const std::vector<int64_t> dims{1, 1, rows, columns};
    const std::vector<int64_t> strides{rows * pitch, rows * pitch, pitch, 1};
    const size_t span = static_cast<size_t>((rows - 1) * pitch + columns);
    GuardedFloats input(span, kPaddingSentinel);
    GuardedFloats initial(span, kPaddingSentinel);
    GuardedFloats expected = initial;
    std::vector<bool> logical(span, false);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < columns; ++col) {
            const size_t index = offset_2d(row, col, pitch);
            input.logical()[index] = static_cast<float>((row + col) % 7 - 3);
            expected.logical()[index] = std::max(0.0f, -input.logical()[index]);
            logical[index] = true;
        }
    }

    CacheTestGraph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT)
         .set_dynamic_shape_enabled(true)
         .set_kernel_cache(cache);
    auto x = graph.tensor(fg::Tensor_attributes().set_uid(kUidA)
                          .set_dim(dims).set_stride(strides));
    auto negative = graph.pointwise(x, fg::Pointwise_attributes()
                                    .set_mode(fe::PointwiseMode_t::NEG));
    negative->set_uid(kUidProduct).set_dim(dims).set_stride(strides);
    auto y = graph.pointwise(negative, fg::Pointwise_attributes()
                             .set_mode(fe::PointwiseMode_t::RELU_FWD));
    y->set_uid(kUidOutput).set_output(true).set_dim(dims).set_stride(strides);

    check(graph.validate(), "validate cache graph");
    check(graph.build_operation_graph(handle), "build dynamic operation graph");
    expect_cached_config(graph, *cache, already_cached);
    check(graph.create_execution_plans({fe::HeurMode_t::A}), "create cached execution plan");
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE), "build cached execution plan");
    expect_cached_config(graph, *cache, true);

    int64_t workspace_size = 0;
    check(graph.get_workspace_size(workspace_size), "query cached plan workspace");
    DeviceBuffer a(input.bytes()), b(initial.bytes()), workspace(static_cast<size_t>(workspace_size));
    upload(a, input, "upload cached input");
    upload(b, initial, "upload cached output guards");
    std::unordered_map<int64_t, void *> bindings{
        {kUidA, static_cast<float *>(a.value) + kGuardElements},
        {kUidOutput, static_cast<float *>(b.value) + kGuardElements},
    };
    check(graph.execute(handle, bindings, workspace.value), "execute cached plan");
    check(cudaStreamSynchronize(stream), "synchronize cached plan");
    std::vector<float> output(initial.values.size());
    download(b, output, initial.bytes(), "read cached output");
    verify_storage(output, expected, &logical, "cached graph output");
}

void expect_cache(const fe::KernelCache &cache, int64_t expected_size,
                  int64_t expected_revision) {
    int64_t size = -1;
    int64_t revision = -1;
    check(cache.size(size), "read kernel cache size");
    check(cache.revision(revision), "read kernel cache revision");
    if (size != expected_size || revision != expected_revision)
        throw std::runtime_error("unexpected cache size or revision: " +
                                 std::to_string(size) + "/" + std::to_string(revision));
}

void run_kernel_cache_acceptance() {
    Handle handle;
    Stream stream;
    check(cudnnSetStream(handle.value, stream.value), "set kernel-cache stream");
    auto cache = std::make_shared<fe::KernelCache>();
    run_cached_pointwise(handle.value, stream.value, cache, 3, 5, 5, false);
    expect_cache(*cache, 1, 1);
    run_cached_pointwise(handle.value, stream.value, cache, 7, 9, 9, true);
    expect_cache(*cache, 1, 1);
    std::puts("PASS cuDNN kernel cache reuses dense kernels across separately built shapes");
    run_cached_pointwise(handle.value, stream.value, cache, 4, 6, 9, false);
    expect_cache(*cache, 2, 2);
    run_cached_pointwise(handle.value, stream.value, cache, 8, 11, 14, true);
    expect_cache(*cache, 2, 2);
    run_cached_pointwise(handle.value, stream.value, cache, 3, 5, 5, true);
    expect_cache(*cache, 2, 2);
    std::puts("PASS cuDNN kernel cache separates pitched dispatch and reuses both variants");

    const auto build_on_worker = [&](int worker) {
        check(cudaSetDevice(0), "select cache worker CUDA device");
        Handle worker_handle;
        Stream worker_stream;
        check(cudnnSetStream(worker_handle.value, worker_stream.value), "set worker cache stream");
        run_cached_pointwise(worker_handle.value, worker_stream.value, cache,
                             5 + worker, 7, 7 + worker, true);
    };
    auto first = std::async(std::launch::async, build_on_worker, 0);
    auto second = std::async(std::launch::async, build_on_worker, 1);
    first.get();
    second.get();
    expect_cache(*cache, 2, 2);
    std::puts("PASS two host threads share a finalized CUDA-context kernel cache");
}

void expect_restore_rejection(const std::string &record, cudnnStatus_t expected) {
    BackendDescriptor cache(CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR);
    check(cudnnBackendSetAttribute(cache.value, CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION,
                                   CUDNN_TYPE_CHAR, static_cast<int64_t>(record.size()), record.data()),
          "set negative-test kernel cache JSON");
    if (cudnnBackendFinalize(cache.value) != expected)
        throw std::runtime_error("invalid kernel cache record returned the wrong status");
}

void save_kernel_cache(const char *path) {
    Handle handle;
    Stream stream;
    check(cudnnSetStream(handle.value, stream.value), "set save stream");
    auto cache = std::make_shared<fe::KernelCache>();
    run_cached_pointwise(handle.value, stream.value, cache, 3, 5, 5, false);
    expect_cache(*cache, 1, 1);
    std::string record;
    check(cache->to_json(record), "serialize resolved cache");

    std::vector<char> short_buffer(record.size(), 'Q');
    int64_t required = -1;
    if (cudnnBackendGetAttribute(cache->get_ptr(), CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION,
                                 CUDNN_TYPE_CHAR, static_cast<int64_t>(record.size()) - 1,
                                 &required, short_buffer.data()) != CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT ||
        required != static_cast<int64_t>(record.size()) ||
        !std::all_of(short_buffer.begin(), short_buffer.end(), [](char c) { return c == 'Q'; }))
        throw std::runtime_error("short cache JSON read did not report required capacity without writing");

    std::ofstream file(path, std::ios::binary);
    file.write(record.data(), static_cast<std::streamsize>(record.size()));
    file.close();
    if (!file)
        throw std::runtime_error("could not write cache JSON");
    std::puts("PASS saved cache JSON and verified short-buffer rejection");
}

void restore_kernel_cache(const char *path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || file.tellg() > 512)
        throw std::runtime_error("invalid cache JSON file size");
    std::string record(static_cast<size_t>(file.tellg()), '\0');
    file.seekg(0);
    if (!file.read(record.data(), static_cast<std::streamsize>(record.size())))
        throw std::runtime_error("could not read cache JSON");

    auto cache = std::make_shared<fe::KernelCache>();
    check(cache->from_json(record), "read cache JSON in new process");
    check(cache->build(nullptr), "finalize cache before creating a CUDA handle");
    expect_cache(*cache, 1, 0);

    Handle handle;
    Stream stream;
    check(cudnnSetStream(handle.value, stream.value), "set restore stream");
    run_cached_pointwise(handle.value, stream.value, cache, 7, 9, 9, true);
    expect_cache(*cache, 1, 0);
    run_cached_pointwise(handle.value, stream.value, cache, 4, 6, 9, false);
    expect_cache(*cache, 2, 1);
    std::puts("PASS restored kernels hit in a fresh process and new entries advance local revision");

    std::string extended;
    check(cache->to_json(extended), "serialize extended restored cache");
    if (extended == record)
        throw std::runtime_error("new cache entry did not change serialized bytes");
    auto reread = std::make_shared<fe::KernelCache>();
    check(reread->from_json(extended), "read extended cache");
    check(reread->build(nullptr), "finalize extended cache");
    expect_cache(*reread, 2, 0);
    run_cached_pointwise(handle.value, stream.value, reread, 8, 11, 14, true);
    std::puts("PASS extended cache reserializes both live entries");

    expect_restore_rejection(record.substr(0, record.size() - 1), CUDNN_STATUS_INVALID_VALUE);
    std::string other_version = record;
    other_version.at(other_version.find("-v1") + 2) = '2';
    expect_restore_rejection(other_version, CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH);
    std::string wrong_digest = record;
    char &digit = wrong_digest.at(wrong_digest.size() - 3);
    digit = digit == '0' ? '1' : '0';
    expect_restore_rejection(wrong_digest, CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH);
    std::puts("PASS malformed JSON, unknown format, and wrong cubin digest rejected");
}
}  // namespace

int main(int argc, char *argv[]) {
    try {
        open_libraries();
        if (argc == 1) {
            run_dynamic_shape_acceptance();
            run_kernel_cache_acceptance();
        } else if (argc == 3 && std::strcmp(argv[1], "--save-cache") == 0) {
            save_kernel_cache(argv[2]);
        } else if (argc == 3 && std::strcmp(argv[1], "--restore-cache") == 0) {
            restore_kernel_cache(argv[2]);
        } else {
            throw std::runtime_error("usage: cudnn_dynamic_shape [--save-cache PATH | --restore-cache PATH]");
        }
        if (fe::cudnn_dlhandle) {
            (void)dlclose(fe::cudnn_dlhandle);
            fe::cudnn_dlhandle = nullptr;
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL cuDNN dynamic shape acceptance: %s\n", error.what());
        if (fe::cudnn_dlhandle) {
            (void)dlclose(fe::cudnn_dlhandle);
            fe::cudnn_dlhandle = nullptr;
        }
        return 1;
    }
}
