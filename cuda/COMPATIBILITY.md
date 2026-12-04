# CUDA compatibility for local inference

[简体中文](COMPATIBILITY.zh-CN.md)

The released workload is llama.cpp b12921 running Qwen3-8B Q4_K_M on the
GeForce RTX 3080 10 GB through the CUDA backend on x86-64 macOS 26.7.4
(`25G424`). See the [GPU and workload list](INFERENCE-COMPATIBILITY.md)
for release support and community validation status.

## Inference API checks

| Area | Verified path |
| --- | --- |
| CUDA Driver and Runtime | The validated RTX 3080 path covers device selection, module and kernel lookup, device memory, transfers, streams, events, and CUDA Graph capture and replay. The matching NVK renderer provides module globals and the shared and local address windows used by the backend. |
| cuBLAS and cuBLASLt | The llama.cpp CUDA backend links the packaged compatibility libraries. CUDA matrix operation fixtures check supported GEMM data types and layouts against reference values. |
| GGML and model execution | Qwen3-8B Q4_K_M offloads all 37 layers to CUDA0. The test covers inference with the packaged renderer and the tested model, quantization, and context settings. |

The archived [SDK API measurements](experiments/SDK-API-VALIDATION.md) record
individual tests for additional API paths and frameworks. A fixture result
describes its operation, layout and hardware combination. A release claim
requires a complete inference run on that configuration.

## Evidence and how to verify

On the released RTX 3080 path, the tested English and Chinese prompts
produced identical output with CUDA Graphs enabled and disabled. The
graph-enabled runs recorded 69/69 and 81/81 successful replays respectively.
The [llama.cpp reproduction and trace guide](tests/ggml-graph/README.md#verifying-cuda-graph-replay)
describes the run and control. Record the actual backend and offloaded layer
count with each result. New GPU qualification also requires module import
and numerical kernel execution. See the [GPU evidence guide](GPU-EVIDENCE.md).
