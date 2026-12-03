# PyTorch 2.8 C10 CUDA validation on Intel macOS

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
The patch disables optional Linux CUDA Driver/NVML and IPC paths. It
accepts the SDK's priority range of zero to zero. Both C10 allocation
backends use their upstream implementations.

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
```

Both modes exercise C10 CUDA device and stream guards, pooled streams and
event-ordered readback. Each checks 258 vector-add results and output guard
words. The native allocator uses a private graph pool and replays the graph
twice. The asynchronous allocator releases allocations used by multiple
streams before the final readback synchronization and trims the CUDA pool
with `emptyCache()`. That mode uses direct kernel launches. CUDA Graph
allocation nodes, ATen dispatch and Python CUDA integration remain open.
