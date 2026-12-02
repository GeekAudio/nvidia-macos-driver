# macuda GEMM fixture

The cubin is an unchanged copy of macuda's `libtinycublas/gemm.sm_86.cubin` at revision `e797e313654ad1c7dd86d60667751ab3872c3a12`. Its SHA-256 is `4b9ae8fa70ce193539c842de715d3a1c4187948e24c019d41855033cfe3096f1`. The binary contains multiple kernels. [Source and upstream binary](https://github.com/Davinchy/macuda/tree/e797e313654ad1c7dd86d60667751ab3872c3a12/cuda-shim/libtinycublas)

`tinyblas_gemm_f32.cu` reproduces the tested kernel from that revision. Its 15 parameters describe column-major matrices, transpose flags, strides, element types and scaling factors. The example selects FP32 input/output and a 16 by 16 thread block. It exercises the existing GPU binary through the NVK-backed CUDA Driver API.

The upstream MIT license accompanies the source and cubin. [License](LICENSE)
