#include <cuda.h>
#include <cuda_runtime_api.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace c10::cuda::_internal {
void setHasPrimaryContext(bool (*query)(DeviceIndex));
}

namespace {

constexpr unsigned Elements = 129;
constexpr size_t AllocationBytes = (Elements + 2) * sizeof(uint32_t);
constexpr uint32_t Guard = 0x9e9e9e9eu;

void require(bool success, const char* operation)
{
    if (!success) {
        std::fprintf(stderr, "Failed: %s\n", operation);
        std::exit(1);
    }
}

#define RT(call) require((call) == cudaSuccess, #call)
#define DR(call) require((call) == CUDA_SUCCESS, #call)

bool has_primary_context(c10::DeviceIndex device)
{
    unsigned int flags;
    int active;
    DR(cuDevicePrimaryCtxGetState(device, &flags, &active));
    return active != 0;
}

} // namespace

int main(int argc, char** argv)
{
    const bool async_graph = argc == 3 && std::strcmp(argv[2], "--async-graph") == 0;
    const bool async_direct = argc == 3 && std::strcmp(argv[2], "--async") == 0;
    const bool async = async_direct || async_graph;
    const bool expandable = argc == 3 && std::strcmp(argv[2], "--expandable") == 0;
    const bool use_graph = !async_direct && !expandable;
    require(argc == 2 || async || expandable,
            "pass the SDK vector-add cubin and optional --async, --async-graph or --expandable");
    DR(cuInit(0));
    c10::cuda::_internal::setHasPrimaryContext(has_primary_context);
    const auto count = c10::cuda::device_count();
    require(count == 1, "C10 device count");
    c10::cuda::CUDAGuard device_guard(0);
    cudaDeviceProp properties;
    RT(cudaGetDeviceProperties(&properties, 0));
    std::printf("C10 CUDA device %s sm_%d%d\n", properties.name, properties.major, properties.minor);
    require(properties.major == 8 && properties.minor == 6, "sm_86 device");

    const auto compute = c10::cuda::getStreamFromPool(-5, 0);
    const auto readback = c10::cuda::getStreamFromPool(5, 0);
    const auto [least, greatest] = c10::cuda::CUDAStream::priority_range();
    require(compute != readback && least == 0 && greatest == 0, "distinct C10 streams with one priority");
    require(compute.priority() == 0 && readback.priority() == 0, "stream priority clamps to zero");
    {
        c10::cuda::CUDAStreamGuard scope(compute);
        require(c10::cuda::getCurrentCUDAStream() == compute, "C10 current stream guard");
    }
    require(c10::cuda::getCurrentCUDAStream() == c10::cuda::getDefaultCUDAStream(),
            "C10 current stream restored");
    auto* allocator = c10::cuda::CUDACachingAllocator::get();
    require(allocator && allocator->name() == (async ? "cudaMallocAsync" : "native"),
            "selected PyTorch CUDA allocator");
    allocator->init(count);

    CUmodule module;
    CUfunction function;
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&function, module, "vector_add"));
    uint32_t *a_host, *b_host, *actual;
    RT(cudaMallocHost(reinterpret_cast<void**>(&a_host), AllocationBytes));
    RT(cudaMallocHost(reinterpret_cast<void**>(&b_host), AllocationBytes));
    RT(cudaMallocHost(reinterpret_cast<void**>(&actual), AllocationBytes));
    cudaEvent_t finished;
    RT(cudaEventCreateWithFlags(&finished, cudaEventDisableTiming));

    const c10::cuda::MempoolId_t graph_pool{1, 0};
    {
        c10::cuda::CUDAStreamGuard scope(compute);
        auto a = allocator->allocate(AllocationBytes);
        auto b = allocator->allocate(AllocationBytes);
        auto read = allocator->allocate(AllocationBytes);
        require(a.device() == c10::Device(c10::DeviceType::CUDA, 0), "C10 allocator device");
        allocator->recordStream(read, readback);
        if (use_graph) {
            allocator->beginAllocateToPool(0, graph_pool, [compute](cudaStream_t stream) {
                return stream == compute.stream();
            });
            RT(cudaStreamBeginCapture(compute.stream(), cudaStreamCaptureModeGlobal));
        }
        auto output = allocator->allocate(AllocationBytes);
        if (expandable) {
            std::vector<c10::DataPtr> held;
            constexpr size_t unit = 768 * 1024;
            for (unsigned i = 0; i < 4; ++i)
                held.push_back(allocator->allocate(unit));
            const auto snapshot = allocator->snapshot();
            require(std::any_of(snapshot.segments.begin(), snapshot.segments.end(),
                    [](const auto& segment) {
                        return segment.is_expandable && segment.total_size >= 4 * 1024 * 1024;
                    }), "C10 grew an expandable segment to two physical mappings");
        }

        auto device_a = reinterpret_cast<CUdeviceptr>(a.get());
        auto device_b = reinterpret_cast<CUdeviceptr>(b.get());
        const auto launch = [&](void* destination) {
            auto device_out = reinterpret_cast<CUdeviceptr>(destination) + sizeof(uint32_t);
            unsigned int elements = Elements;
            void* arguments[] = {&device_a, &device_b, &device_out, &elements};
            RT(cudaMemsetAsync(destination, 0x9e, AllocationBytes, compute.stream()));
            DR(cuLaunchKernel(function, 3, 1, 1, 64, 1, 1, 0, compute.stream(), arguments, nullptr));
        };
        cudaGraphExec_t executable = nullptr;
        if (use_graph) {
            if (async_graph) {
                auto scratch = allocator->allocate(AllocationBytes);
                launch(scratch.get());
                RT(cudaMemcpyAsync(output.get(), scratch.get(), AllocationBytes,
                                   cudaMemcpyDeviceToDevice, compute.stream()));
                scratch.clear();
            } else {
                launch(output.get());
            }
            cudaGraph_t graph;
            RT(cudaStreamEndCapture(compute.stream(), &graph));
            allocator->endAllocateToPool(0, graph_pool);
            if (async_graph) {
                size_t count = 0;
                RT(cudaGraphGetNodes(graph, nullptr, &count));
                std::vector<cudaGraphNode_t> nodes(count);
                RT(cudaGraphGetNodes(graph, nodes.data(), &count));
                size_t allocations = 0, frees = 0;
                for (auto node : nodes) {
                    cudaGraphNodeType type;
                    RT(cudaGraphNodeGetType(node, &type));
                    allocations += type == cudaGraphNodeTypeMemAlloc;
                    frees += type == cudaGraphNodeTypeMemFree;
                }
                require(allocations == 2 && frees == 1, "C10 recorded two allocations and one free");
            } else {
                require(allocator->getPoolUseCount(0, graph_pool) == 1, "C10 graph pool retained");
            }
            RT(cudaGraphInstantiateWithFlags(&executable, graph,
                async_graph ? cudaGraphInstantiateFlagAutoFreeOnLaunch : 0));
            RT(cudaGraphDestroy(graph));
        }
        allocator->recordStream(output, readback);

        for (uint32_t run = 0; run < 2; ++run) {
            for (uint32_t i = 0; i < Elements; ++i) {
                a_host[i] = i * 2654435761u + run;
                b_host[i] = 0x98765432u ^ (17u * i + run);
            }
            a_host[Elements] = a_host[Elements + 1] = b_host[Elements] = b_host[Elements + 1] = 0;
            RT(cudaMemcpyAsync(a.get(), a_host, AllocationBytes, cudaMemcpyHostToDevice, compute.stream()));
            RT(cudaMemcpyAsync(b.get(), b_host, AllocationBytes, cudaMemcpyHostToDevice, compute.stream()));
            if (!use_graph)
                launch(output.get());
            else
                RT(cudaGraphLaunch(executable, compute.stream()));
            RT(cudaEventRecord(finished, compute.stream()));
            RT(cudaStreamWaitEvent(readback.stream(), finished, 0));
            RT(cudaMemcpyPeerAsync(read.get(), 0, output.get(), 0, AllocationBytes, readback.stream()));
            RT(cudaMemcpyAsync(actual, read.get(), AllocationBytes, cudaMemcpyDeviceToHost, readback.stream()));
            if (async_direct && run == 1) {
                output.clear();
                read.clear();
            }
            readback.synchronize();
            require(readback.query(), "C10 reports completed readback");
            require(actual[0] == Guard && actual[Elements + 1] == Guard, "GPU output guards");
            for (unsigned i = 0; i < Elements; ++i)
                require(actual[i + 1] == a_host[i] + b_host[i], "GPU vector-add value");
        }
        if (!async) {
            require(cudaMemcpyPeerAsync(read.get(), 1, output.get(), 0, 4, readback.stream())
                        == cudaErrorInvalidDevice,
                    "peer copy rejects an unavailable device");
            (void)cudaGetLastError();
        }
        if (use_graph) {
            RT(cudaGraphExecDestroy(executable));
            output.clear();
            allocator->releasePool(0, graph_pool);
        }
    }
    if (async) {
        RT(cudaDeviceSynchronize());
        const auto cached = allocator->getDeviceStats(0);
        constexpr auto total = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        require(cached.allocated_bytes[total].current == 0 &&
                cached.reserved_bytes[total].current >= (async_graph ? 3 : 4) * AllocationBytes,
                "C10 reports GPU memory retained in the CUDA pool");
    }
    allocator->emptyCache();
    const auto stats = allocator->getDeviceStats(0);
    constexpr auto total = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    require(stats.allocated_bytes[total].current == 0 &&
            stats.reserved_bytes[total].current == 0,
            "C10 released allocated and cached bytes");
    RT(cudaEventDestroy(finished));
    DR(cuModuleUnload(module));
    RT(cudaFreeHost(actual));
    RT(cudaFreeHost(b_host));
    RT(cudaFreeHost(a_host));
    if (async_graph) {
        uint64_t reserved;
        RT(cudaDeviceGraphMemTrim(0));
        RT(cudaDeviceGetGraphMemAttribute(0, cudaGraphMemAttrReservedMemCurrent, &reserved));
        require(reserved == 0, "graph allocations retired");
        puts("PASS PyTorch C10 cudaMallocAsync CUDA Graph replay and automatic free, 258 guarded GPU values");
    } else if (expandable) {
        puts("PASS PyTorch C10 expandable segments, two physical mappings and 258 guarded GPU values");
    } else {
        puts(async
            ? "PASS PyTorch C10 cudaMallocAsync, cross-stream retirement and trim, 258 guarded GPU values"
            : "PASS PyTorch C10 native allocator, pooled streams and CUDA Graph replay, 258 guarded GPU values");
    }
    return 0;
}
