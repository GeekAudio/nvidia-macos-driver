# PyTorch 2.8 C10 CUDA validation on Intel macOS

[简体中文](PYTORCH-C10.zh-CN.md)

Archived experiment. Commands in this record that use fixture-relative paths run from [the original fixture directory](../tests/pytorch-c10/).

The validation target builds PyTorch's C10 base and CUDA libraries. It adds
the local CUDA SDK as an imported Runtime target, so C10 uses the SDK's
Mach-O libraries with the official CUDA 12.9 headers. The input source is
PyTorch v2.8.0 at ba56102387ef21a3b04b357e5b183d48f0afefc7. Use the commits
from that tree for the three external C10 dependencies.

| Source | Commit |
| --- | --- |
| fmt | 40626af88bd7df9a5fb80be7b25ac85b122d6c21 |
| nlohmann JSON | 55f93686c01528224f448c19128836e7df245f72 |
| cpuinfo | 5e3d2445e6a84d9599bee2bf78edbb4d80865e1d |

Apply the Darwin patch to a scratch copy of the pinned PyTorch source.
The patch disables Linux NVML and IPC paths, accepts the SDK's priority range
and connects the native expandable allocator to CUDA virtual memory.
Expandable segments use device-local allocations and cap each VA arena to
the selected NVK renderer's buffer limit.

Set PATCH to the path of pytorch-v2.8.0-darwin.patch, PYTORCH_SOURCE to
the scratch tree, and FMT_SOURCE, JSON_SOURCE and CPUINFO_SOURCE to the
matching source roots. Set CUDA_SDK to the versioned SDK directory and
CUDA_TOOLKIT_HEADERS to the semicolon-separated CUDA Runtime, CRT and
CCCL include directories.

```sh
(cd "$PYTORCH_SOURCE" && git apply --check "$PATCH" && git apply "$PATCH")
cmake -S . -B "$C10_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=x86_64 \
  -DPYTORCH_SOURCE="$PYTORCH_SOURCE" -DFMT_SOURCE="$FMT_SOURCE" \
  -DJSON_SOURCE="$JSON_SOURCE" -DCPUINFO_SOURCE="$CPUINFO_SOURCE" \
  -DCUDA_SDK_BIN="$CUDA_SDK/bin" -DCUDA_TOOLKIT_HEADERS="$CUDA_TOOLKIT_HEADERS"
cmake --build "$C10_BUILD" --target c10_cuda_smoke
"$C10_BUILD/c10_cuda_smoke" "$CUDA_SDK/cuda/kernels/vector_add.sm_86.cubin"
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync \
  "$C10_BUILD/c10_cuda_smoke" "$CUDA_SDK/cuda/kernels/vector_add.sm_86.cubin" --async
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync \
  "$C10_BUILD/c10_cuda_smoke" "$CUDA_SDK/cuda/kernels/vector_add.sm_86.cubin" --async-graph
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$C10_BUILD/c10_cuda_smoke" "$CUDA_SDK/cuda/kernels/vector_add.sm_86.cubin" --expandable
```

All four modes exercise C10 CUDA device and stream guards, pooled streams
and event-ordered readback. Each checks 258 vector-add results and output
guard words. The native allocator uses a private graph pool. The direct
asynchronous mode releases allocations used by multiple streams before
readback synchronization and trims the CUDA pool with `emptyCache()`.
The asynchronous graph mode captures allocations for a scratch buffer
and an output buffer. It frees the scratch buffer in the graph and replays
twice with automatic free for the surviving output. Graph reserved bytes
return to zero after the final replay, executable destruction and output
release. The expandable mode requires a compatible sparse NVK renderer. It
checks that C10 grows one segment across two physical mappings, runs the same
GPU workload and returns cached bytes to zero. Python CUDA integration
remains open.
