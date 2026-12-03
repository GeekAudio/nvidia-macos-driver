# FP32 cuDNN kernels

The convolution forward and gradient kernels implement the FP32 cuDNN subset described below. They use contiguous NCHW tensors and OIHW filters. Both implement groups, stride, symmetric padding, dilation, and alpha/beta accumulation. A zero beta skips the read of the destination tensor.
Each launch passes one 104-byte parameter block by value. CUDA Graph captures
retain that block per node. Custom convolution overrides must use the v2
entry and argument ABI from this SDK.

## Forward

`conv2d_f32.cu` provides `nvk_cudnn_conv2d_f32_v2`, with one thread gathering each output element. Mode 0 performs cross-correlation. Mode 1 reverses the filter in both spatial dimensions for mathematical convolution.

## Backward

`conv2d_backward_f32.cu` provides one entry, `nvk_cudnn_conv2d_backward_f32_v2`. Each thread gathers one destination gradient element. Both v2 entries use the parameter structure in `conv2d_f32_abi.h`:

- `mode & 1`: 0 for cross-correlation, 1 for convolution with the spatial filter flip.
- `mode & 2`: 0 computes dX; 2 computes dW.
- dX mode: `x` points to the dX destination, `w` to the forward weights, and `y` to dY.
- dW mode: `x` points to the forward input, `w` to the dW destination, and `y` to dY.

The host must bound each tensor and the selected gradient destination to fewer than 2^32 elements. Flat indices and divisions are 32-bit; tensor address offsets use 64-bit arithmetic. The dX inverse-stride coordinates use unsigned 32-bit arithmetic with underflow and divisibility checks. Coordinate spans must fit the host's validated signed 32-bit bounds.

## Softmax forward and backward

`nvk_cudnn_softmax_f32` takes one 160-byte parameter block by value. Each block of 256 threads reduces one INSTANCE or CHANNEL group. Forward subtracts the group maximum before computing the exponential sum. LOG returns the shifted input minus the log of that sum. Given forward output `y` and incoming gradient `dy`, backward computes `y * (dy - sum(y * dy))` for ordinary Softmax and `dy - exp(y) * sum(dy)` for LOG. The host supports rank-4 FP32 descriptors with element strides. Zero beta skips the destination read.

The checked-in PTX and cubin reproduced byte-for-byte with Apple Clang 21.0.0 (clang-2100.1.1.101), NVPTX-enabled LLVM `llc` 22.1.8, and NVIDIA nvJitLink 12.9.86. From the repository root, select those compiler executables when rebuilding.

```sh
CLANG=/usr/bin/clang LLC=/path/to/llvm-22/bin/llc ./cuda/kernels/cudnn/build_softmax_ptx.sh
./cuda/kernels/cudnn/build_softmax_cubin.sh ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

| File | SHA-256 |
| --- | --- |
| `softmax_f32.ptx` | `50c375364e2ff659a3ab3fe641e1bd21361bd983cd2fef75706b5ce3ad7df309` |
| `softmax_f32.sm_86.cubin` | `54fb113d356e1bb1168854d4855ec8c911447f73256f874001d31c5014d627fa` |

## Pointwise forward

`pointwise_f32.cu` provides `nvk_cudnn_pointwise_f32` for contiguous four-
dimensional NCHW FP32 output. It supports the backend ADD, MUL, and RELU_FWD
modes. ADD computes `alpha1 * X + alpha2 * B`; MUL computes
`(alpha1 * X) * (alpha2 * B)`. ReLU applies `alpha1` before lower and upper
clipping, using the configured lower clip slope and NaN propagation mode. A
zero lower slope directly returns the lower clip for values below that bound,
including negative infinity. Input element strides encode dimensions broadcast from size one. The wrapper
submits the kernel to the requested stream and retains its module per CUDA
context. These three pointwise operations are the current implementation; the
kernel does not cover other cuDNN pointwise modes.

Rebuild the checked-in `sm_86` image with Clang/LLVM's NVPTX backend and NVIDIA
nvJitLink 12.9.86:

```sh
CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  ./cuda/kernels/cudnn/build_pointwise_ptx.sh
./cuda/kernels/cudnn/build_pointwise_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

The cubin has one visible global kernel entry and 23 scalar ABI parameters. Its
PTX and cubin rebuild byte-for-byte with the recorded toolchain. An RTX 3080
`sm_86` probe passed broadcast ADD/MUL with non-unit alpha values, explicit
stream ordering, and output guards. Standard ReLU and nonzero clip/slope ReLU
passed NaN and infinity checks. The zero-slope branch returns the clip for
negative infinity. The standalone wrapper probe does not replace validation of
full operation graphs.

SHA-256:

- Pointwise CUDA source: `309fc4bc184bc16a44b4924398aa354119958418094fcdbe261fbc8f75bada54`
- Pointwise PTX: `7d3c4819aa60038ecfaab2103352a15da2525f86146dd1bbd9ba2d0aa63b367e`
- Pointwise sm_86 cubin: `4773b3579c13348ff10f35015cdd70b22ad06a890408459d362f91641933b542`

## Legacy activation forward and backward

`cudnnActivationForward` and `cudnnActivationBackward` execute FP32 sigmoid,
ReLU, tanh, clipped ReLU, ELU and Swish on positive-stride rank-4 tensors.
Clipped ReLU uses the descriptor's ceiling, ELU uses its alpha, and Swish
uses its separate beta parameter (default 1). The two ReLU modes respect
the descriptor's NaN policy. Both calls support alpha/beta accumulation.
Zero beta skips the destination read. In-place forward and in-place
backward (dy = dx) require matching descriptor metadata. The clipped ReLU
mask uses the open interval (0, ceiling). ELU uses the positive-side
derivative at zero. Standalone IDENTITY and other data types are unsupported.

The `nvk_cudnn_activation_f32_v2` entry takes one 136-byte parameter block by
value, uses a flat 128-thread launch, and computes offsets from the four
descriptor strides. Rebuild its sm_86 image with the NVPTX backend and
nvJitLink:

```sh
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_activation_ptx.sh
./cuda/kernels/cudnn/build_activation_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

The fixture ABI is checked from both PTX and cubin at packaging time. Hardware
numerical validation is recorded separately in the compatibility report.

SHA-256:

- Activation CUDA C: `2e459a46930edb38c94733d4c1323c4f4d3cdee6ef038ef8f3a38b2c0af295c7`
- Activation PTX: `791cf0b7e6d37c964a3980284671261680b78dabd50028bdd6c517a8143345ba`
- Activation sm_86 cubin: `faaa173c5ed72bdedcf2ec52b978b4798e565cf7b0fe9d5782cd7382c6595bcf`
- Activation ABI header: `2aa4234125a5c64d495f5f2a407a3e9d4e13684a8b8bbb90a16721756a7a141c`

## Legacy batch normalization inference

`nvk_cudnn_batchnorm_inference_f32` accepts a single 128-byte parameter block.
Each thread normalizes one value using the device-resident scale, bias, mean
and variance. Parameter strides broadcast the statistics over the batch and,
in spatial mode, over height and width. `NVK_CUDNN_BATCHNORM_CUBIN` overrides
the bundled image. Rebuild it with LLVM 21 and nvJitLink 12.9.86:

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh
```

## Legacy batch normalization training

`nvk_cudnn_batchnorm_training_f32_v3` accepts a 272-byte parameter block and
launches 128 threads per block. Each block processes one or more independent
normalization groups using shared-memory reductions with FP64 accumulators.
Its forward path can save FP32 mean and inverse standard deviation and update
running statistics. Its backward path reduces scale and bias gradients before
writing individual input gradients. The graph forward and backward paths share this kernel. They support separate
channel strides for scale, bias, saved and running statistics, and gradients.
`NVK_CUDNN_BATCHNORM_TRAINING_CUBIN`
overrides the bundled image. Supply an output directory and the `training`
mode to the same rebuild script:

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh ./cuda/kernels/cudnn training
```

## Batch normalization in a cuDNN graph

`nvk_cudnn_batchnorm_graph_f32` accepts a 128-byte argument block. Each GPU
thread processes one or more output elements and reads channel statistics
through the supplied parameter strides. The graph passes inverse standard
deviation directly. Use `NVK_CUDNN_BATCHNORM_GRAPH_CUBIN` to select an alternate
image. Rebuild the sm_86 fixture with the `graph` mode:

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh ./cuda/kernels/cudnn graph
```

## Rebuild

The PTX is generated from CUDA C with Clang/LLVM 21.1.8's NVPTX backend. nvJitLink 12.9.86 links each PTX input into a compact sm_86 cubin. The runtime imports the prebuilt cubin through `VK_NVX_binary_import`; it does not require a CUDA compiler or JIT linker.

With a Clang and `llc` build that has NVPTX support, plus nvJitLink 12.9.86:

```sh
# Forward
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_ptx.sh
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit /path/to/libnvJitLink.so.12

# Backward
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_ptx.sh \
  ./cuda/kernels/cudnn/conv2d_backward_f32.cu \
  ./cuda/kernels/cudnn/conv2d_backward_f32.ptx
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit \
  /path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin \
  ./cuda/kernels/cudnn/conv2d_backward_f32.ptx
```

Each cubin has one visible 104-byte parameter matching the shared ABI. Both regenerated images reproduced byte for byte with this toolchain.

## Validation and limits

Three small forward-convolution cases passed comparison against a CPU reference on sm_86. Two backward cases ran on sm_86 and covered both dX and dW; each reported maximum error 0. Larger shapes, performance, other GPU architectures, other data types, and non-contiguous layouts remain unvalidated. These kernels do not implement the complete cuDNN API.

SHA-256:

- Forward CUDA C: `ad47b624c7f58ffd94d4056052d964628254aee18d14934739a5e3e6f6e56703`
- Forward PTX: `9bf9456e9e23b96c26e2f0051404da4c0bd433173ba813d1e6b68035f06c3181`
- Forward sm_86 cubin: `5241e9c1a29af6c0a903352716daa44babc5c69663fd646a3274520c03e408e2`
- Backward CUDA C: `68ff264ab18885d97dbed6d6d654c4a5ea160648d0354164435af2e403c6adfa`
- Backward PTX: `6268d54e4b1a6865c120f985be6d5dd9361923440f1729d8fbade327f3fa8e80`
- Backward sm_86 cubin: `175a1448e981d23e183e06d86fb2404b4d8d25b8264f8c39f317b380c5192ad6`
- Shared ABI header: `50dca5a064ef418fec804c1162168396b3f10f3fe83b2f4f39b00931632fa262`
