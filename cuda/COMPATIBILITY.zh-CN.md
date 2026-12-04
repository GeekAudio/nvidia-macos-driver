# 本地推理的 CUDA 兼容性

[English](COMPATIBILITY.md)

已发布验证的配置为 x86-64 macOS 26.7.4（`25G424)）、GeForce RTX 3080 10 GB，
通过 llama.cpp b12921 的 CUDA 后端运行 Qwen3-8B Q4_K_M。
[显卡和工作负载列表](INFERENCE-COMPATIBILITY.md#简体中文)记录正式支持范围和社区验证状态。

## 推理 API 验收

| 范围 | 已验证路径 |
| --- | --- |
| CUDA Driver 和 Runtime | RTX 3080 上已验证设备选择、模块及内核查询、显存、数据传输、流、事件，以及 CUDA Graph 捕获与回放。匹配的 NVK 渲染器提供后端使用的模块全局符号，以及共享和局部地址窗口。 |
| cuBLAS 和 cuBLASLt | llama.cpp CUDA 后端链接随包发布的兼容库。CUDA 矩阵运算测试将受支持的 GEMM 数据类型和布局与参考值对比。 |
| GGML 与整模型执行 | Qwen3-8B Q4_K_M 全部 37 层卸载到 CUDA0。验证范围为包内渲染器及实测的模型、量化和上下文设置。 |

其他 API 路径和框架的单项测试见[历史 SDK API 验证](experiments/SDK-API-VALIDATION.zh-CN.md)。
每项结果仅适用于记录的算子、布局和硬件组合。列入正式发布支持还需在对应配置上完成整模型推理。

## 验收证据与复测方法

在正式支持的 RTX 3080 上，已测的中文和英文提示在开启和关闭 CUDA Graph 时生成内容一致。
开启后，英文和中文分别记录了 69/69 和 81/81 次成功回放。
复测命令及关闭 CUDA Graph 的对照见[llama.cpp 复测与跟踪指南](tests/ggml-graph/README.zh-CN.md#verifying-cuda-graph-replay)。
每次测试都应记录实际使用的后端及卸载层数。新显卡还须验证模块导入和内核数值执行，
详见[显卡证据采集](GPU-EVIDENCE.md#简体中文)。
