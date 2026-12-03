# cuDNN kernels

The 2D convolution kernels support forward, input gradient and filter gradient
with FP32, FP16 or BF16 storage and FP32 accumulation. All three operations
support groups, stride, symmetric padding, dilation, and alpha/beta scaling.
Zero beta skips the destination read.

The packed FP32 NCHW/OIHW path still uses the v2 kernel entries with one
104-byte launch parameter block. Each cubin also supplies three v3 entries
for FP32, FP16 and BF16. A 152-byte v3 block appends the input, weight and
output element strides in logical NCHW/OIHW axis order. This supports pitched
data tensors and packed OIHW or OHWI filters. CUDA Graph retains the argument
block by value per node. Overrides must export the selected entry with its
corresponding argument ABI.

## Forward

`conv2d_f32.cu` provides `nvk_cudnn_conv2d_f32_v2`, with one thread gathering each output element. The v3 variants perform the same gather through element strides. Mode 0 performs cross-correlation. Mode 1 reverses the filter in both spatial dimensions for mathematical convolution.

## Backward

`conv2d_backward_f32.cu` provides `nvk_cudnn_conv2d_backward_f32_v2` and three v3 variants. Each thread gathers one destination gradient element. The v2 entries use the parameter structure in `conv2d_f32_abi.h`:

- `mode & 1`: 0 for cross-correlation, 1 for convolution with the spatial filter flip.
- `mode & 2`: 0 computes dX; 2 computes dW.
- dX mode: `x` points to the dX destination, `w` to the forward weights, and `y` to dY.
- dW mode: `x` points to the forward input, `w` to the dW destination, and `y` to dY.

The host must bound each tensor and the selected gradient destination to fewer than 2^32 elements. Flat indices and divisions are 32-bit; tensor address offsets use 64-bit arithmetic. The dX inverse-stride coordinates use unsigned 32-bit arithmetic with underflow and divisibility checks. Coordinate spans must fit the host's validated signed 32-bit bounds.

## 3D convolution

The `conv3d.cu` image provides forward, input gradient and filter gradient
entries for FP32, FP16 and BF16. Each entry takes one 200-byte parameter
block. The block contains addresses, extents and element strides for the input,
filter and output tensors, plus padding, step, dilation, group count, mode
and FP32 scaling. The runtime selects the entry for the operation and storage
type. Each thread gathers one destination value with FP32 accumulation.

Legacy convolution accepts symmetric padding via Nd descriptors. Backend
plans may supply different pre/post padding. Kernels use pre-padding to
locate filter taps and rely on the validated output extent for the far edge.
`NVK_CUDNN_CONV3D_CUBIN` overrides the packaged sm_86 image.

Rebuild with the same Clang, LLVM and nvJitLink used for 2D convolution.

```sh
fixture=./cuda/kernels/cudnn/conv3d
./cuda/kernels/cudnn/build_ptx.sh "$fixture.cu" "$fixture.ptx"
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit \
  /path/to/libnvJitLink.so.12 "$fixture.sm_86.cubin" "$fixture.ptx"
```

| File | SHA-256 |
| --- | --- |
| `conv3d.ptx` | `3bb4d7b62c73147390d9c7068e704746d8829917917dea58e07a2478c5949e8a` |
| `conv3d.sm_86.cubin` | `64cb087d4129875c0be23dc223a5514192f4f59894b678c9d5841b68e34d222d` |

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

The convolution fixtures rebuild with Apple Clang 21.0.0 and LLVM llc 22.1.8. nvJitLink 12.9.86 links each PTX input into a compact sm_86 cubin. The runtime imports the prebuilt cubin through `VK_NVX_binary_import`; it does not require a CUDA compiler or JIT linker.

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

Each cubin exports one v2 entry with a 104-byte parameter and three v3 entries
with 152-byte parameters. Both regenerated images reproduced byte for byte.

## Validation and limits

The RTX 3080 suite checked FP32, FP16 and BF16 forward, input gradients and
filter gradients against a CPU scatter reference for grouped convolutions
with pitch, dilation, padding and two storage layouts. Legacy calls and
Backend CUDA Graph replay passed 5,688 comparisons. The cuDNN Frontend also
checked 72 FP16/BF16 forward and gradient values.

| File | SHA-256 |
| --- | --- |
| `conv2d_f32.cu` | `dc6ad3b233f24eb4d6cdb37bf8cf0cd146b151d8a76bf56db2a254e6be67ae90` |
| `conv2d_f32.ptx` | `e29aaf37415170fc62ac7efd97558d42f68572a0f0df404621d1799793639222` |
| `conv2d_f32.sm_86.cubin` | `990dd0537ed699a0a623b92d0deb3903b01b6e16cb2521c160effa01052b0de4` |
| `conv2d_backward_f32.cu` | `019b7a1cbb148c7aea3159447cb78a6c3429f4170c3ae43f6a7ec5a385fe28e0` |
| `conv2d_backward_f32.ptx` | `2b1d2929c9da651bf7ea0e8c62b1cbb3d6ad30c23891a5fd017915861c54a8b1` |
| `conv2d_backward_f32.sm_86.cubin` | `8c6696caa79a5ac98cec59960b8a0bbe585c33ad5467745d4cddb7652a154af0` |
| `conv2d_f32_abi.h` | `e10a31219ca5a72751dfd5d9c1f0897a1300c056be016100930996134c4d9e55` |
| `conv2d_device.h` | `38c9767a11b9f00296dff24cf0513e16e92d3e1b241c0794d5581f1e1ff8dea9` |
