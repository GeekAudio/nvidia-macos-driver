// Hardware regression for NVIDIA cuDNN Frontend LayerNorm and RMSNorm graphs.
// Build with the pinned cuDNN Frontend headers; this test is run by the local NVK backend.
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include "cudnn_test_float16.h"
#include <dlfcn.h>
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cudnn_frontend {
void *cudnn_dlhandle = nullptr;
}

namespace {
namespace fe = cudnn_frontend;

constexpr float kEpsilon = 1.0e-5f;
constexpr size_t kGuardElements = 16;
constexpr float kFloatCanary = -117.25f;
constexpr uint16_t kNarrowCanary = 0x7bff;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS) throw std::runtime_error(cudnnGetErrorString(status));
}

void check(fe::error_t status) {
    if (status.is_bad()) throw std::runtime_error(status.get_message());
}

struct Handle {
    cudnnHandle_t value{};
    Handle() { check(cudnnCreate(&value)); }
    ~Handle() { cudnnDestroy(value); }
    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;
};

struct DeviceAllocation {
    void *ptr{};
    explicit DeviceAllocation(size_t bytes) {
        if (bytes) check(cudaMalloc(&ptr, bytes));
    }
    ~DeviceAllocation() {
        if (ptr) cudaFree(ptr);
    }
    DeviceAllocation(const DeviceAllocation &) = delete;
    DeviceAllocation &operator=(const DeviceAllocation &) = delete;
};

template <typename T>
struct GuardedTensor {
    std::vector<T> host;
    DeviceAllocation device;
    size_t span{};

    GuardedTensor(size_t element_span, T canary)
        : host(element_span + 2 * kGuardElements, canary),
          device(host.size() * sizeof(T)), span(element_span) {}

    T *host_data() { return host.data() + kGuardElements; }
    const T *host_data() const { return host.data() + kGuardElements; }
    void *device_data() const {
        return static_cast<unsigned char *>(device.ptr) + kGuardElements * sizeof(T);
    }

    void upload() {
        check(cudaMemcpy(device.ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download() {
        check(cudaMemcpy(host.data(), device.ptr, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void verify_untouched(const std::vector<bool> &written, const char *name) const {
        if (written.size() != span) throw std::runtime_error("internal guarded tensor mask size mismatch");
        for (size_t i = 0; i < host.size(); ++i) {
            bool is_logical = false;
            if (i >= kGuardElements && i < kGuardElements + span)
                is_logical = written[i - kGuardElements];
            if (!is_logical && host[i] != (std::is_same_v<T, float> ? static_cast<T>(kFloatCanary)
                                                                       : static_cast<T>(kNarrowCanary))) {
                throw std::runtime_error(std::string("cuDNN Norm overwrote guarded/padded storage in ") + name);
            }
        }
    }
};

enum class NormKind { Layer, RMS };

struct Case {
    int rank;
    std::vector<int64_t> dims;
    int normalized_axes;
    bool training;
};

std::vector<int64_t> padded_strides(const std::vector<int64_t> &dims, int salt) {
    std::vector<int64_t> strides(dims.size(), 1);
    int64_t stride = 1 + (salt % 2);
    for (int axis = static_cast<int>(dims.size()) - 1; axis >= 0; --axis) {
        strides[axis] = stride;
        stride = stride * dims[axis] + 1 + ((axis + salt) % 3);
    }
    return strides;
}

size_t physical_span(const std::vector<int64_t> &dims, const std::vector<int64_t> &strides) {
    if (dims.size() != strides.size() || dims.empty())
        throw std::runtime_error("invalid cuDNN Norm test tensor layout");
    int64_t last = 0;
    for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] <= 0 || strides[i] <= 0) throw std::runtime_error("non-positive test tensor dimension/stride");
        last += (dims[i] - 1) * strides[i];
    }
    return static_cast<size_t>(last + 1);
}

std::vector<int64_t> broadcast_dims(const std::vector<int64_t> &dims, int normalized_axes) {
    auto result = dims;
    for (int axis = static_cast<int>(dims.size()) - normalized_axes; axis < static_cast<int>(dims.size()); ++axis)
        result[axis] = 1;
    return result;
}

std::vector<size_t> logical_offsets(const std::vector<int64_t> &dims, const std::vector<int64_t> &strides) {
    std::vector<size_t> offsets;
    size_t count = 1;
    for (int64_t dim : dims) count *= static_cast<size_t>(dim);
    offsets.reserve(count);
    std::vector<int64_t> coord(dims.size(), 0);
    for (size_t linear = 0; linear < count; ++linear) {
        size_t remainder = linear;
        for (int axis = static_cast<int>(dims.size()) - 1; axis >= 0; --axis) {
            coord[axis] = static_cast<int64_t>(remainder % static_cast<size_t>(dims[axis]));
            remainder /= static_cast<size_t>(dims[axis]);
        }
        int64_t offset = 0;
        for (size_t axis = 0; axis < dims.size(); ++axis) offset += coord[axis] * strides[axis];
        offsets.push_back(static_cast<size_t>(offset));
    }
    return offsets;
}

std::vector<bool> offset_mask(size_t span, const std::vector<size_t> &offsets) {
    std::vector<bool> mask(span, false);
    for (size_t offset : offsets) {
        if (offset >= span) throw std::runtime_error("test tensor offset exceeds guarded allocation");
        if (mask[offset]) throw std::runtime_error("test tensor layout has overlapping elements");
        mask[offset] = true;
    }
    return mask;
}

size_t tensor_offset(const std::vector<int64_t> &coord, const std::vector<int64_t> &strides) {
    int64_t offset = 0;
    for (size_t axis = 0; axis < coord.size(); ++axis) offset += coord[axis] * strides[axis];
    return static_cast<size_t>(offset);
}

bool close_enough(float actual, float expected, float abs_tol, float rel_tol) {
    return std::fabs(actual - expected) <= abs_tol + rel_tol * std::fabs(expected);
}

void select_libraries() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void *>(&cudaRuntimeGetVersion), &info) ||
        setenv("CUDNN_FRONTEND_CUDART_LIB_NAME", info.dli_fname, 0) != 0)
        throw std::runtime_error("could not select the linked macOS CUDA Runtime library");
    if (!dladdr(reinterpret_cast<const void *>(&cudnnCreate), &info) ||
        !(fe::cudnn_dlhandle = dlopen(info.dli_fname, RTLD_NOW)))
        throw std::runtime_error("could not open the linked macOS cuDNN library");
}

template <typename T>
float load_value(cudnnDataType_t type, T value) {
    if constexpr (std::is_same_v<T, float>) return value;
    return cudnn_test_decode16(type, value);
}

template <typename T>
void store_value(cudnnDataType_t type, T &destination, float value) {
    if constexpr (std::is_same_v<T, float>) destination = value;
    else destination = cudnn_test_encode16(type, value);
}

template <typename T>
void run_norm_case(Handle &handle, NormKind kind, cudnnDataType_t type, const Case &test_case,
                   bool explicit_scale = true) {
    const auto storage_type = type == CUDNN_DATA_HALF ? fe::DataType_t::HALF
        : type == CUDNN_DATA_BFLOAT16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::FLOAT;
    const std::string label = std::string(kind == NormKind::Layer ? "LayerNorm " : "RMSNorm ") +
        (type == CUDNN_DATA_FLOAT ? "FP32" : type == CUDNN_DATA_HALF ? "FP16" : "BF16") +
        (test_case.training ? " training" : " inference") + " rank " + std::to_string(test_case.rank);
    const std::vector<int64_t> x_dims = test_case.dims;
    const std::vector<int64_t> x_strides = padded_strides(x_dims, 0);
    const std::vector<int64_t> y_strides = padded_strides(x_dims, 1);
    auto affine_dims = explicit_scale ? x_dims : std::vector<int64_t>{};
    if (explicit_scale)
        std::fill(affine_dims.begin(), affine_dims.end() - test_case.normalized_axes, 1);
    const auto affine_strides = explicit_scale ? padded_strides(affine_dims, 2) : std::vector<int64_t>{};
    const auto stats_dims = broadcast_dims(x_dims, test_case.normalized_axes);
    const auto stats_strides = padded_strides(stats_dims, 0);
    const auto x_offsets = logical_offsets(x_dims, x_strides);
    const auto y_offsets = logical_offsets(x_dims, y_strides);
    const auto affine_offsets = explicit_scale ? logical_offsets(affine_dims, affine_strides) : std::vector<size_t>{};
    const auto stats_offsets = logical_offsets(stats_dims, stats_strides);
    const size_t x_span = physical_span(x_dims, x_strides);
    const size_t y_span = physical_span(x_dims, y_strides);
    const size_t affine_span = explicit_scale ? physical_span(affine_dims, affine_strides) : 0;
    const size_t stats_span = physical_span(stats_dims, stats_strides);

    fe::graph::Graph graph;
    graph.set_io_data_type(storage_type)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    auto x = graph.tensor(fe::graph::Tensor_attributes().set_name("norm_x").set_data_type(storage_type)
                              .set_dim(x_dims).set_stride(x_strides));
    std::shared_ptr<fe::graph::Tensor_attributes> scale;
    std::shared_ptr<fe::graph::Tensor_attributes> bias;
    if (explicit_scale) {
        scale = graph.tensor(fe::graph::Tensor_attributes().set_name("norm_scale").set_data_type(fe::DataType_t::FLOAT)
                                 .set_dim(affine_dims).set_stride(affine_strides));
        if (kind == NormKind::Layer || test_case.training) {
            bias = graph.tensor(fe::graph::Tensor_attributes().set_name("norm_bias").set_data_type(fe::DataType_t::FLOAT)
                                    .set_dim(affine_dims).set_stride(affine_strides));
        }
    }
    auto epsilon = graph.tensor(kEpsilon);
    std::shared_ptr<fe::graph::Tensor_attributes> y, mean, inv_variance;
    if (kind == NormKind::Layer) {
        auto options = fe::graph::Layernorm_attributes()
            .set_forward_phase(test_case.training ? fe::NormFwdPhase_t::TRAINING : fe::NormFwdPhase_t::INFERENCE)
            .set_epsilon(epsilon);
        std::tie(y, mean, inv_variance) = graph.layernorm(x, scale, bias, std::move(options));
    } else {
        auto options = fe::graph::Rmsnorm_attributes()
            .set_forward_phase(test_case.training ? fe::NormFwdPhase_t::TRAINING : fe::NormFwdPhase_t::INFERENCE)
            .set_epsilon(epsilon);
        if (bias) options.set_bias(bias);
        std::tie(y, inv_variance) = graph.rmsnorm(x, scale, std::move(options));
    }
    y->set_output(true).set_data_type(storage_type).set_dim(x_dims).set_stride(y_strides);
    if (test_case.training) {
        if (kind == NormKind::Layer)
            mean->set_output(true).set_data_type(fe::DataType_t::FLOAT).set_dim(stats_dims).set_stride(stats_strides);
        inv_variance->set_output(true).set_data_type(fe::DataType_t::FLOAT).set_dim(stats_dims).set_stride(stats_strides);
    } else if (mean || inv_variance) {
        throw std::runtime_error(label + ": inference unexpectedly returned saved statistics");
    }

    check(graph.validate());
    check(graph.build_operation_graph(handle.value));
    check(graph.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}));
    check(graph.check_support());
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));
    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes < 0) throw std::runtime_error(label + ": negative workspace size");
    DeviceAllocation workspace(static_cast<size_t>(workspace_bytes));

    const bool narrow = type != CUDNN_DATA_FLOAT;
    const size_t x_count = x_offsets.size();
    GuardedTensor<T> x_dev(x_span, static_cast<T>(narrow ? kNarrowCanary : kFloatCanary));
    GuardedTensor<T> y_dev(y_span, static_cast<T>(narrow ? kNarrowCanary : kFloatCanary));
    GuardedTensor<float> scale_dev(affine_span, kFloatCanary);
    GuardedTensor<float> bias_dev(affine_span, kFloatCanary);
    GuardedTensor<float> mean_dev(test_case.training && kind == NormKind::Layer ? stats_span : 0, kFloatCanary);
    GuardedTensor<float> inv_dev(test_case.training ? stats_span : 0, kFloatCanary);
    const auto x_mask = offset_mask(x_span, x_offsets);
    const auto y_mask = offset_mask(y_span, y_offsets);
    const auto affine_mask = explicit_scale ? offset_mask(affine_span, affine_offsets) : std::vector<bool>{};
    const auto stats_mask = test_case.training ? offset_mask(stats_span, stats_offsets) : std::vector<bool>{};

    std::vector<float> x_values(x_count);
    for (size_t i = 0; i < x_count; ++i) {
        const float value = (static_cast<int>((i * 7 + static_cast<size_t>(test_case.rank * 3)) % 19) - 9) * 0.09375f;
        store_value(type, x_dev.host_data()[x_offsets[i]], value);
        x_values[i] = load_value(type, x_dev.host_data()[x_offsets[i]]);
    }
    std::vector<float> scale_values(affine_offsets.size(), 1.0f);
    std::vector<float> bias_values(affine_offsets.size(), 0.0f);
    for (size_t i = 0; i < affine_offsets.size(); ++i) {
        scale_values[i] = 0.65f + static_cast<float>((i * 5 + 2) % 9) * 0.0625f;
        bias_values[i] = (static_cast<int>((i * 3 + 1) % 7) - 3) * 0.03125f;
        scale_dev.host_data()[affine_offsets[i]] = scale_values[i];
        bias_dev.host_data()[affine_offsets[i]] = bias_values[i];
    }
    x_dev.upload();
    y_dev.upload();
    if (explicit_scale) {
        scale_dev.upload();
        bias_dev.upload();
    }
    if (test_case.training) {
        if (kind == NormKind::Layer) mean_dev.upload();
        inv_dev.upload();
    }
    const auto x_before = x_dev.host;
    const auto scale_before = scale_dev.host;
    const auto bias_before = bias_dev.host;

    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, x_dev.device_data()}, {y, y_dev.device_data()}};
    if (scale) bindings.emplace(scale, scale_dev.device_data());
    if (bias) bindings.emplace(bias, bias_dev.device_data());
    if (test_case.training) {
        if (kind == NormKind::Layer) bindings.emplace(mean, mean_dev.device_data());
        bindings.emplace(inv_variance, inv_dev.device_data());
    }
    check(graph.execute(handle.value, bindings, workspace.ptr));
    x_dev.download();
    y_dev.download();
    if (x_dev.host != x_before)
        throw std::runtime_error(label + ": read-only X input was modified");
    if (explicit_scale) {
        scale_dev.download();
        bias_dev.download();
        if (scale_dev.host != scale_before || bias_dev.host != bias_before)
            throw std::runtime_error(label + ": read-only affine input was modified");
    }
    if (test_case.training) {
        if (kind == NormKind::Layer) mean_dev.download();
        inv_dev.download();
    }
    x_dev.verify_untouched(x_mask, "X");
    y_dev.verify_untouched(y_mask, "Y");
    if (explicit_scale) {
        scale_dev.verify_untouched(affine_mask, "scale");
        bias_dev.verify_untouched(affine_mask, "bias");
    }
    if (test_case.training) {
        if (kind == NormKind::Layer) mean_dev.verify_untouched(stats_mask, "mean");
        inv_dev.verify_untouched(stats_mask, "inverse variance");
    }

    std::vector<int64_t> coords(x_dims.size(), 0);
    std::vector<float> row_values;
    std::vector<int64_t> row_axes;
    std::vector<int64_t> norm_axes;
    for (int axis = 0; axis < test_case.rank - test_case.normalized_axes; ++axis) row_axes.push_back(axis);
    for (int axis = test_case.rank - test_case.normalized_axes; axis < test_case.rank; ++axis) norm_axes.push_back(axis);
    size_t row_count = 1;
    size_t norm_count = 1;
    for (int axis : row_axes) row_count *= static_cast<size_t>(x_dims[axis]);
    for (int axis : norm_axes) norm_count *= static_cast<size_t>(x_dims[axis]);
    const float abs_tol = type == CUDNN_DATA_FLOAT ? 2.5e-4f : type == CUDNN_DATA_HALF ? 1.8e-3f : 1.3e-2f;
    const float stat_abs_tol = 2.5e-4f;
    for (size_t row = 0; row < row_count; ++row) {
        size_t remainder = row;
        for (int i = static_cast<int>(row_axes.size()) - 1; i >= 0; --i) {
            const int axis = static_cast<int>(row_axes[static_cast<size_t>(i)]);
            coords[static_cast<size_t>(axis)] = static_cast<int64_t>(remainder % static_cast<size_t>(x_dims[axis]));
            remainder /= static_cast<size_t>(x_dims[axis]);
        }
        row_values.clear();
        row_values.reserve(norm_count);
        float mean_ref = 0.0f;
        float square_mean = 0.0f;
        for (size_t element = 0; element < norm_count; ++element) {
            size_t norm_remainder = element;
            for (int i = static_cast<int>(norm_axes.size()) - 1; i >= 0; --i) {
                const int axis = static_cast<int>(norm_axes[static_cast<size_t>(i)]);
                coords[static_cast<size_t>(axis)] =
                    static_cast<int64_t>(norm_remainder % static_cast<size_t>(x_dims[axis]));
                norm_remainder /= static_cast<size_t>(x_dims[axis]);
            }
            size_t logical_linear = 0;
            for (size_t axis = 0; axis < x_dims.size(); ++axis)
                logical_linear = logical_linear * static_cast<size_t>(x_dims[axis]) +
                    static_cast<size_t>(coords[axis]);
            const float value = x_values[logical_linear];
            row_values.push_back(value);
            mean_ref += value;
            square_mean += value * value;
        }
        mean_ref /= static_cast<float>(norm_count);
        square_mean /= static_cast<float>(norm_count);
        float variance_ref = square_mean;
        if (kind == NormKind::Layer) {
            variance_ref = 0.0f;
            for (float value : row_values) {
                const float centered = value - mean_ref;
                variance_ref += centered * centered;
            }
            variance_ref /= static_cast<float>(norm_count);
        } else {
            mean_ref = 0.0f;
        }
        const float inverse_ref = 1.0f / std::sqrt(variance_ref + kEpsilon);
        coords.assign(x_dims.size(), 0);
        remainder = row;
        for (int i = static_cast<int>(row_axes.size()) - 1; i >= 0; --i) {
            const int axis = static_cast<int>(row_axes[static_cast<size_t>(i)]);
            coords[static_cast<size_t>(axis)] = static_cast<int64_t>(remainder % static_cast<size_t>(x_dims[axis]));
            remainder /= static_cast<size_t>(x_dims[axis]);
        }
        if (test_case.training) {
            size_t stats_offset = tensor_offset(coords, stats_strides);
            if (kind == NormKind::Layer &&
                !close_enough(mean_dev.host_data()[stats_offset], mean_ref, stat_abs_tol, 2.0e-4f))
                throw std::runtime_error(label + ": saved mean disagrees with CPU reference");
            if (!close_enough(inv_dev.host_data()[stats_offset], inverse_ref, stat_abs_tol, 2.0e-4f))
                throw std::runtime_error(label + ": saved inverse standard deviation disagrees with CPU reference");
        }
        for (size_t element = 0; element < norm_count; ++element) {
            size_t norm_remainder = element;
            for (int i = static_cast<int>(norm_axes.size()) - 1; i >= 0; --i) {
                const int axis = static_cast<int>(norm_axes[static_cast<size_t>(i)]);
                coords[static_cast<size_t>(axis)] =
                    static_cast<int64_t>(norm_remainder % static_cast<size_t>(x_dims[axis]));
                norm_remainder /= static_cast<size_t>(x_dims[axis]);
            }
            const float value = row_values[element];
            const size_t output_offset = tensor_offset(coords, y_strides);
            float expected = kind == NormKind::Layer ? (value - mean_ref) * inverse_ref : value * inverse_ref;
            if (explicit_scale) {
                std::vector<int64_t> param_coord(coords.size());
                for (size_t axis = 0; axis < coords.size(); ++axis)
                    param_coord[axis] = affine_dims[axis] == 1 ? 0 : coords[axis];
                const size_t param_offset = tensor_offset(param_coord, affine_strides);
                expected *= scale_dev.host_data()[param_offset];
                if (bias) expected += bias_dev.host_data()[param_offset];
            }
            const float actual = load_value(type, y_dev.host_data()[output_offset]);
            if (!close_enough(actual, expected, abs_tol, type == CUDNN_DATA_FLOAT ? 3.0e-4f : 2.0e-3f)) {
                std::fprintf(stderr, "%s output mismatch: actual %.8g expected %.8g\n",
                             label.c_str(), actual, expected);
                throw std::runtime_error(label + ": output disagrees with CPU reference");
            }
        }
    }
    std::printf("PASS cuDNN Frontend %s, dims=%zu axes=%d%s, %zu values, guarded strided buffers\n",
                label.c_str(), x_dims.size(), test_case.normalized_axes,
                test_case.normalized_axes > 1 ? " multi-axis" : "", x_count);
}

void run() {
    select_libraries();
    Handle handle;
    const std::vector<Case> cases{
        {2, {2, 3}, 1, true},
        {3, {2, 2, 3}, 1, false},
        {4, {2, 2, 3, 2}, 2, true},
        {5, {2, 2, 2, 3, 2}, 2, false},
    };
    for (NormKind kind : {NormKind::Layer, NormKind::RMS}) {
        for (cudnnDataType_t type : {CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16}) {
            for (const Case &test_case : cases) {
                if (type == CUDNN_DATA_FLOAT) run_norm_case<float>(handle, kind, type, test_case);
                else run_norm_case<uint16_t>(handle, kind, type, test_case);
            }
        }
    }
    // Exercise the Frontend's optional affine path without an explicit scale tensor.
    run_norm_case<float>(handle, NormKind::Layer, CUDNN_DATA_FLOAT, {2, {2, 3}, 1, true}, false);
    run_norm_case<float>(handle, NormKind::RMS, CUDNN_DATA_FLOAT, {2, {2, 3}, 1, true}, false);
}
}  // namespace

int main() {
    int result = 0;
    try {
        run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        result = 1;
    }
    if (cudnn_frontend::cudnn_dlhandle) dlclose(cudnn_frontend::cudnn_dlhandle);
    return result;
}
