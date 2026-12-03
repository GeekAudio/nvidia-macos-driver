// Hardware regression for NVIDIA cuDNN Frontend 1.33.0 normalization backward.
// Each graph runs training forward statistics directly into backward as virtual tensors.
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include "cudnn_test_float16.h"
#include <dlfcn.h>
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <tuple>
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
        : host(element_span + 2 * kGuardElements, canary), device(host.size() * sizeof(T)), span(element_span) {}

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
        const T canary = std::is_same_v<T, float> ? static_cast<T>(kFloatCanary) : static_cast<T>(kNarrowCanary);
        for (size_t i = 0; i < host.size(); ++i) {
            bool is_written = false;
            if (i >= kGuardElements && i < kGuardElements + span)
                is_written = written[i - kGuardElements];
            if (!is_written && host[i] != canary)
                throw std::runtime_error(std::string("cuDNN Norm backward overwrote guarded/padded storage in ") +
                                         name);
        }
    }
};

enum class NormKind { Layer, RMS };

struct Case {
    int rank;
    std::vector<int64_t> dims;
    int normalized_axes;
};

std::vector<int64_t> padded_strides(const std::vector<int64_t> &dims, int salt) {
    std::vector<int64_t> strides(dims.size(), 1);
    int64_t stride = 1 + (salt % 2);
    for (int axis = static_cast<int>(dims.size()) - 1; axis >= 0; --axis) {
        strides[static_cast<size_t>(axis)] = stride;
        stride = stride * dims[static_cast<size_t>(axis)] + 1 + ((axis + salt) % 3);
    }
    return strides;
}

size_t physical_span(const std::vector<int64_t> &dims, const std::vector<int64_t> &strides) {
    if (dims.size() != strides.size() || dims.empty())
        throw std::runtime_error("invalid cuDNN Norm backward test tensor layout");
    int64_t last = 0;
    for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] <= 0 || strides[i] <= 0)
            throw std::runtime_error("non-positive test tensor dimension/stride");
        last += (dims[i] - 1) * strides[i];
    }
    return static_cast<size_t>(last + 1);
}

std::vector<int64_t> broadcast_dims(const std::vector<int64_t> &dims, int normalized_axes) {
    auto result = dims;
    for (int axis = static_cast<int>(dims.size()) - normalized_axes; axis < static_cast<int>(dims.size()); ++axis)
        result[static_cast<size_t>(axis)] = 1;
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
            coord[static_cast<size_t>(axis)] = static_cast<int64_t>(remainder % static_cast<size_t>(dims[axis]));
            remainder /= static_cast<size_t>(dims[axis]);
        }
        size_t offset = 0;
        for (size_t axis = 0; axis < dims.size(); ++axis)
            offset += static_cast<size_t>(coord[axis] * strides[axis]);
        offsets.push_back(offset);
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

size_t row_major_index(const std::vector<int64_t> &coord, const std::vector<int64_t> &dims) {
    size_t result = 0;
    for (size_t axis = 0; axis < dims.size(); ++axis)
        result = result * static_cast<size_t>(dims[axis]) + static_cast<size_t>(coord[axis]);
    return result;
}

bool close_enough(double actual, double expected, double abs_tol, double rel_tol) {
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
void run_norm_backward_case(Handle &handle, NormKind kind, cudnnDataType_t type, const Case &test_case,
                            bool explicit_scale = true) {
    const auto storage_type = type == CUDNN_DATA_HALF ? fe::DataType_t::HALF
        : type == CUDNN_DATA_BFLOAT16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::FLOAT;
    const std::string label = std::string(kind == NormKind::Layer ? "LayerNorm backward " : "RMSNorm backward ") +
        (type == CUDNN_DATA_FLOAT ? "FP32" : type == CUDNN_DATA_HALF ? "FP16" : "BF16") +
        " rank " + std::to_string(test_case.rank) + (explicit_scale ? " affine" : " no-scale");
    const auto &x_dims = test_case.dims;
    const auto x_strides = padded_strides(x_dims, 0);
    const auto dy_strides = padded_strides(x_dims, 1);
    const auto dx_strides = padded_strides(x_dims, 2);
    auto affine_dims = explicit_scale ? x_dims : std::vector<int64_t>{};
    if (explicit_scale)
        std::fill(affine_dims.begin(), affine_dims.end() - test_case.normalized_axes, 1);
    const auto affine_strides = explicit_scale ? padded_strides(affine_dims, 2) : std::vector<int64_t>{};
    const auto stats_dims = broadcast_dims(x_dims, test_case.normalized_axes);
    const auto stats_strides = padded_strides(stats_dims, 0);
    const auto x_offsets = logical_offsets(x_dims, x_strides);
    const auto dy_offsets = logical_offsets(x_dims, dy_strides);
    const auto dx_offsets = logical_offsets(x_dims, dx_strides);
    const auto affine_offsets = explicit_scale ? logical_offsets(affine_dims, affine_strides) : std::vector<size_t>{};
    const size_t x_span = physical_span(x_dims, x_strides);
    const size_t dy_span = physical_span(x_dims, dy_strides);
    const size_t dx_span = physical_span(x_dims, dx_strides);
    const size_t affine_span = explicit_scale ? physical_span(affine_dims, affine_strides) : 0;

    fe::graph::Graph graph;
    graph.set_io_data_type(storage_type)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
    auto x = graph.tensor(fe::graph::Tensor_attributes().set_name("norm_bwd_x").set_data_type(storage_type)
                              .set_dim(x_dims).set_stride(x_strides));
    auto dy = graph.tensor(fe::graph::Tensor_attributes().set_name("norm_bwd_dy").set_data_type(storage_type)
                               .set_dim(x_dims).set_stride(dy_strides));
    std::shared_ptr<fe::graph::Tensor_attributes> scale;
    std::shared_ptr<fe::graph::Tensor_attributes> bias;
    if (explicit_scale) {
        scale = graph.tensor(fe::graph::Tensor_attributes().set_name("norm_bwd_scale")
                                 .set_data_type(fe::DataType_t::FLOAT).set_dim(affine_dims).set_stride(affine_strides));
        if (kind == NormKind::Layer) {
            bias = graph.tensor(fe::graph::Tensor_attributes().set_name("norm_bwd_bias")
                                    .set_data_type(fe::DataType_t::FLOAT).set_dim(affine_dims).set_stride(affine_strides));
        }
    }
    auto epsilon = graph.tensor(kEpsilon);
    std::shared_ptr<fe::graph::Tensor_attributes> forward_y;
    std::shared_ptr<fe::graph::Tensor_attributes> mean;
    std::shared_ptr<fe::graph::Tensor_attributes> inv_variance;
    std::array<std::shared_ptr<fe::graph::Tensor_attributes>, 3> backward_outputs;
    if (kind == NormKind::Layer) {
        auto fwd_options = fe::graph::Layernorm_attributes()
            .set_forward_phase(fe::NormFwdPhase_t::TRAINING).set_epsilon(epsilon);
        std::tie(forward_y, mean, inv_variance) = graph.layernorm(x, scale, bias, std::move(fwd_options));
        forward_y->set_output(false).set_data_type(storage_type).set_dim(x_dims).set_stride(x_strides);
        mean->set_output(false).set_data_type(fe::DataType_t::FLOAT).set_dim(stats_dims).set_stride(stats_strides);
        inv_variance->set_output(false).set_data_type(fe::DataType_t::FLOAT).set_dim(stats_dims).set_stride(stats_strides);
        auto bwd_options = fe::graph::Layernorm_backward_attributes().set_compute_data_type(fe::DataType_t::FLOAT);
        bwd_options.set_saved_mean_and_inv_variance(mean, inv_variance);
        backward_outputs = graph.layernorm_backward(dy, x, scale, std::move(bwd_options));
    } else {
        auto fwd_options = fe::graph::Rmsnorm_attributes()
            .set_forward_phase(fe::NormFwdPhase_t::TRAINING).set_epsilon(epsilon);
        std::tie(forward_y, inv_variance) = graph.rmsnorm(x, scale, std::move(fwd_options));
        forward_y->set_output(false).set_data_type(storage_type).set_dim(x_dims).set_stride(x_strides);
        inv_variance->set_output(false).set_data_type(fe::DataType_t::FLOAT).set_dim(stats_dims).set_stride(stats_strides);
        auto bwd_options = fe::graph::Rmsnorm_backward_attributes()
            .set_compute_data_type(fe::DataType_t::FLOAT).has_dbias(false);
        backward_outputs = graph.rmsnorm_backward(dy, x, scale, inv_variance, std::move(bwd_options));
    }
    auto dx = backward_outputs[0];
    dx->set_output(true).set_data_type(storage_type).set_dim(x_dims).set_stride(dx_strides);
    auto dscale = backward_outputs[1];
    auto dbias = backward_outputs[2];
    if (explicit_scale) {
        if (!dscale || (kind == NormKind::Layer && !dbias))
            throw std::runtime_error(label + ": Frontend omitted expected affine gradients");
        dscale->set_output(true).set_data_type(fe::DataType_t::FLOAT).set_dim(affine_dims).set_stride(affine_strides);
        if (dbias)
            dbias->set_output(true).set_data_type(fe::DataType_t::FLOAT).set_dim(affine_dims).set_stride(affine_strides);
    } else if (dscale || dbias) {
        throw std::runtime_error(label + ": no-scale path unexpectedly returned affine gradients");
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
    const T input_canary = static_cast<T>(narrow ? kNarrowCanary : kFloatCanary);
    GuardedTensor<T> x_dev(x_span, input_canary);
    GuardedTensor<T> dy_dev(dy_span, input_canary);
    GuardedTensor<T> dx_dev(dx_span, input_canary);
    GuardedTensor<float> scale_dev(affine_span, kFloatCanary);
    GuardedTensor<float> bias_dev(affine_span, kFloatCanary);
    GuardedTensor<float> dscale_dev(affine_span, kFloatCanary);
    GuardedTensor<float> dbias_dev(affine_span, kFloatCanary);
    const auto x_mask = offset_mask(x_span, x_offsets);
    const auto dy_mask = offset_mask(dy_span, dy_offsets);
    const auto dx_mask = offset_mask(dx_span, dx_offsets);
    const auto affine_mask = explicit_scale ? offset_mask(affine_span, affine_offsets) : std::vector<bool>{};

    std::vector<float> x_values(x_offsets.size());
    std::vector<float> dy_values(dy_offsets.size());
    for (size_t i = 0; i < x_offsets.size(); ++i) {
        const float x_value = (static_cast<int>((i * 7 + static_cast<size_t>(test_case.rank * 3)) % 19) - 9) * 0.09375f;
        const float dy_value = (static_cast<int>((i * 11 + static_cast<size_t>(test_case.rank)) % 17) - 8) * 0.078125f;
        store_value(type, x_dev.host_data()[x_offsets[i]], x_value);
        store_value(type, dy_dev.host_data()[dy_offsets[i]], dy_value);
        x_values[i] = load_value(type, x_dev.host_data()[x_offsets[i]]);
        dy_values[i] = load_value(type, dy_dev.host_data()[dy_offsets[i]]);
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
    dy_dev.upload();
    dx_dev.upload();
    if (explicit_scale) {
        scale_dev.upload();
        bias_dev.upload();
        dscale_dev.upload();
        if (kind == NormKind::Layer) dbias_dev.upload();
    }
    const auto x_before = x_dev.host;
    const auto dy_before = dy_dev.host;
    const auto scale_before = scale_dev.host;
    const auto bias_before = bias_dev.host;
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {x, x_dev.device_data()}, {dy, dy_dev.device_data()}, {dx, dx_dev.device_data()}};
    if (explicit_scale) {
        bindings.emplace(scale, scale_dev.device_data());
        if (bias) bindings.emplace(bias, bias_dev.device_data());
        bindings.emplace(dscale, dscale_dev.device_data());
        if (dbias) bindings.emplace(dbias, dbias_dev.device_data());
    }
    check(graph.execute(handle.value, bindings, workspace.ptr));
    x_dev.download();
    dy_dev.download();
    dx_dev.download();
    if (explicit_scale) {
        scale_dev.download();
        bias_dev.download();
        dscale_dev.download();
        if (dbias) dbias_dev.download();
    }
    if (x_dev.host != x_before || dy_dev.host != dy_before)
        throw std::runtime_error(label + ": read-only input was modified");
    if (explicit_scale && (scale_dev.host != scale_before || bias_dev.host != bias_before))
        throw std::runtime_error(label + ": read-only affine input was modified");
    x_dev.verify_untouched(x_mask, "X");
    dy_dev.verify_untouched(dy_mask, "DY");
    dx_dev.verify_untouched(dx_mask, "DX");
    if (explicit_scale) {
        scale_dev.verify_untouched(affine_mask, "scale");
        bias_dev.verify_untouched(affine_mask, "bias");
        dscale_dev.verify_untouched(affine_mask, "dscale");
        if (dbias) dbias_dev.verify_untouched(affine_mask, "dbias");
    }

    size_t row_count = 1;
    size_t norm_count = 1;
    for (int axis = 0; axis < test_case.rank - test_case.normalized_axes; ++axis)
        row_count *= static_cast<size_t>(x_dims[static_cast<size_t>(axis)]);
    for (int axis = test_case.rank - test_case.normalized_axes; axis < test_case.rank; ++axis)
        norm_count *= static_cast<size_t>(x_dims[static_cast<size_t>(axis)]);
    std::vector<double> expected_dx(x_offsets.size(), 0.0);
    std::vector<double> expected_dscale(affine_offsets.size(), 0.0);
    std::vector<double> expected_dbias(affine_offsets.size(), 0.0);
    std::vector<double> row_x(norm_count);
    std::vector<double> row_dy(norm_count);
    std::vector<size_t> logical_indices(norm_count);
    std::vector<size_t> parameter_indices(norm_count);
    std::vector<int64_t> coords(x_dims.size(), 0);
    const int row_axes = test_case.rank - test_case.normalized_axes;
    for (size_t row = 0; row < row_count; ++row) {
        size_t remainder = row;
        for (int axis = row_axes - 1; axis >= 0; --axis) {
            const size_t d = static_cast<size_t>(x_dims[static_cast<size_t>(axis)]);
            coords[static_cast<size_t>(axis)] = static_cast<int64_t>(remainder % d);
            remainder /= d;
        }
        double mean = 0.0;
        for (size_t element = 0; element < norm_count; ++element) {
            remainder = element;
            for (int axis = test_case.rank - 1; axis >= row_axes; --axis) {
                const size_t d = static_cast<size_t>(x_dims[static_cast<size_t>(axis)]);
                coords[static_cast<size_t>(axis)] = static_cast<int64_t>(remainder % d);
                remainder /= d;
            }
            const size_t index = row_major_index(coords, x_dims);
            logical_indices[element] = index;
            row_x[element] = x_values[index];
            row_dy[element] = dy_values[index];
            if (kind == NormKind::Layer) mean += row_x[element];
            if (explicit_scale) {
                auto param_coord = coords;
                for (size_t axis = 0; axis < param_coord.size(); ++axis)
                    if (affine_dims[axis] == 1) param_coord[axis] = 0;
                parameter_indices[element] = row_major_index(param_coord, affine_dims);
            }
        }
        mean /= static_cast<double>(norm_count);
        double variance = 0.0;
        for (double value : row_x) {
            const double centered = kind == NormKind::Layer ? value - mean : value;
            variance += centered * centered;
        }
        variance /= static_cast<double>(norm_count);
        const double inverse = 1.0 / std::sqrt(variance + static_cast<double>(kEpsilon));
        double sum_scaled_gradient = 0.0;
        double sum_scaled_gradient_xhat = 0.0;
        for (size_t element = 0; element < norm_count; ++element) {
            const double xhat = (kind == NormKind::Layer ? row_x[element] - mean : row_x[element]) * inverse;
            const double scaled_gradient =
                row_dy[element] * (explicit_scale ? scale_values[parameter_indices[element]] : 1.0);
            sum_scaled_gradient += scaled_gradient;
            sum_scaled_gradient_xhat += scaled_gradient * xhat;
            if (explicit_scale) {
                const size_t parameter = parameter_indices[element];
                expected_dscale[parameter] += row_dy[element] * xhat;
                if (kind == NormKind::Layer) expected_dbias[parameter] += row_dy[element];
            }
        }
        for (size_t element = 0; element < norm_count; ++element) {
            const double xhat = (kind == NormKind::Layer ? row_x[element] - mean : row_x[element]) * inverse;
            const double scale_value = explicit_scale ? scale_values[parameter_indices[element]] : 1.0;
            const double correction = kind == NormKind::Layer
                ? (sum_scaled_gradient + xhat * sum_scaled_gradient_xhat) / static_cast<double>(norm_count)
                : (xhat * sum_scaled_gradient_xhat) / static_cast<double>(norm_count);
            expected_dx[logical_indices[element]] = inverse * (row_dy[element] * scale_value - correction);
        }
    }

    const double dx_abs_tol = type == CUDNN_DATA_FLOAT ? 3.5e-4
        : type == CUDNN_DATA_HALF ? 2.5e-3 : 1.6e-2;
    const double grad_abs_tol = type == CUDNN_DATA_FLOAT ? 3.5e-4
        : type == CUDNN_DATA_HALF ? 2.5e-3 : 1.6e-2;
    const double rel_tol = type == CUDNN_DATA_FLOAT ? 5.0e-4 : 3.0e-3;
    for (size_t i = 0; i < x_offsets.size(); ++i) {
        const double actual = load_value(type, dx_dev.host_data()[dx_offsets[i]]);
        if (!close_enough(actual, expected_dx[i], dx_abs_tol, rel_tol)) {
            std::fprintf(stderr, "%s dX[%zu] mismatch: actual %.9g expected %.9g\n", label.c_str(), i,
                         actual, expected_dx[i]);
            throw std::runtime_error(label + ": dX disagrees with CPU double reference");
        }
    }
    if (explicit_scale) {
        for (size_t i = 0; i < affine_offsets.size(); ++i) {
            const double actual_scale = dscale_dev.host_data()[affine_offsets[i]];
            if (!close_enough(actual_scale, expected_dscale[i], grad_abs_tol, rel_tol)) {
                std::fprintf(stderr, "%s dScale[%zu] mismatch: actual %.9g expected %.9g\n", label.c_str(), i,
                             actual_scale, expected_dscale[i]);
                throw std::runtime_error(label + ": dScale disagrees with CPU double reference");
            }
            if (dbias) {
                const double actual_bias = dbias_dev.host_data()[affine_offsets[i]];
                if (!close_enough(actual_bias, expected_dbias[i], grad_abs_tol, rel_tol)) {
                    std::fprintf(stderr, "%s dBias[%zu] mismatch: actual %.9g expected %.9g\n", label.c_str(), i,
                                 actual_bias, expected_dbias[i]);
                    throw std::runtime_error(label + ": dBias disagrees with CPU double reference");
                }
            }
        }
    }
    std::printf("PASS cuDNN Frontend 1.33.0 %s dims=%zu axes=%d%s, %zu values, same-graph training stats\n",
                label.c_str(), x_dims.size(), test_case.normalized_axes,
                test_case.normalized_axes > 1 ? " multi-axis" : "", x_offsets.size());
}

void run() {
    select_libraries();
    Handle handle;
    const std::vector<Case> cases{
        {2, {2, 4}, 1},
        {3, {2, 2, 4}, 2},
        {4, {2, 2, 2, 3}, 1},
        {5, {2, 2, 2, 3, 2}, 3},
    };
    for (NormKind kind : {NormKind::Layer, NormKind::RMS}) {
        for (cudnnDataType_t type : {CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16}) {
            for (const Case &test_case : cases) {
                if (type == CUDNN_DATA_FLOAT)
                    run_norm_backward_case<float>(handle, kind, type, test_case);
                else
                    run_norm_backward_case<uint16_t>(handle, kind, type, test_case);
            }
        }
    }
    // The Frontend supports scale-free dX-only backward; cover both normalization formulas.
    run_norm_backward_case<float>(handle, NormKind::Layer, CUDNN_DATA_FLOAT, {2, {2, 4}, 1}, false);
    run_norm_backward_case<float>(handle, NormKind::RMS, CUDNN_DATA_FLOAT, {2, {2, 4}, 1}, false);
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
