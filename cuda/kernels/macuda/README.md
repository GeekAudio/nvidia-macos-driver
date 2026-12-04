# macuda GEMM fixture

[简体中文](#简体中文)

The cubin is an unchanged copy of macuda's `libtinycublas/gemm.sm_86.cubin` at revision `e797e313654ad1c7dd86d60667751ab3872c3a12`. Its SHA-256 is `4b9ae8fa70ce193539c842de715d3a1c4187948e24c019d41855033cfe3096f1`. The binary contains multiple kernels. [Source and upstream binary](https://github.com/Davinchy/macuda/tree/e797e313654ad1c7dd86d60667751ab3872c3a12/cuda-shim/libtinycublas)

`tinyblas_gemm_f32.cu` reproduces the tested kernel from that revision. Its 15 parameters describe column-major matrices, transpose flags, strides, element types and scaling factors. The example selects FP32 input/output and a 16 by 16 thread block. It exercises the existing GPU binary through the NVK-backed CUDA Driver API.

The upstream MIT license accompanies the source and cubin. [License](LICENSE)

## 简体中文

此 cubin 原样复制自 macuda 修订 `e797e313654ad1c7dd86d60667751ab3872c3a12`
的 `libtinycublas/gemm.sm_86.cubin`。其 SHA-256 为
`4b9ae8fa70ce193539c842de715d3a1c4187948e24c019d41855033cfe3096f1`。
二进制包含多个内核。[源码及上游二进制](https://github.com/Davinchy/macuda/tree/e797e313654ad1c7dd86d60667751ab3872c3a12/cuda-shim/libtinycublas)

`tinyblas_gemm_f32.cu` 复现该修订中通过测试的内核。其 15 个参数描述列主序矩阵、
转置标志、步长、元素类型和缩放因子。示例使用 FP32 输入和输出及 16×16 线程块，
并通过由 NVK 提供后端的 CUDA Driver API 执行现有 GPU 二进制。

上游 MIT 许可随源码和 cubin 一同提供。[许可证](LICENSE)
