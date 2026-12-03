import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import pathlib
from threading import Barrier

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


def check_runtime(expected_prefix, cudnn_version):
    origin = pathlib.Path(torch._C.__file__).resolve()
    if expected_prefix.resolve() not in origin.parents:
        raise RuntimeError(f"Unexpected PyTorch C extension at {origin}")
    if not torch.cuda.is_available():
        raise RuntimeError("Python torch.cuda reports no device")
    torch.cuda.init()
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor) != (8, 6):
        raise RuntimeError(f"Unexpected CUDA device {device.name}")
    if not torch.backends.cudnn.is_available() or torch.backends.cudnn.version() != cudnn_version:
        raise RuntimeError("Unexpected cuDNN provider/version")
    print(f"PASS Python torch.cuda initializes {device.name}, cuDNN {cudnn_version}")


def check_vectors():
    expected = torch.arange(513, dtype=torch.float32) * 2 + 3
    actual = torch.arange(513, dtype=torch.float32, device="cuda") * 2 + 3
    if not actual.is_cuda:
        raise RuntimeError("Expected a CUDA tensor")
    torch.testing.assert_close(actual.cpu(), expected)
    print("PASS 513 upstream PyTorch CUDA vector results")


def check_autograd():
    inputs = torch.arange(17, dtype=torch.float32, device="cuda").requires_grad_()
    loss = inputs.square().sum()
    torch.testing.assert_close(loss.item(), 1496.0)
    loss.backward()
    if inputs.grad is None or not inputs.grad.is_cuda:
        raise RuntimeError("Expected a CUDA gradient from the autograd worker")
    torch.testing.assert_close(inputs.grad.cpu(), torch.arange(17, dtype=torch.float32) * 2)
    print("PASS upstream PyTorch CUDA autograd worker, 17 gradients")


def check_streams_and_graph():
    x_cpu = torch.arange(513, dtype=torch.float32)
    x = x_cpu.to("cuda")
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    start = torch.cuda.Event()
    start.record(torch.cuda.current_stream())
    ready = torch.cuda.Event()
    with torch.cuda.stream(producer):
        producer.wait_event(start)
        produced = x.mul(2.0)
        ready.record()
    with torch.cuda.stream(consumer):
        consumer.wait_event(ready)
        result = produced.add(3.0)
    consumer.synchronize()
    torch.testing.assert_close(result.cpu(), x_cpu.mul(2.0).add(3.0))
    print("PASS Python CUDA cross-stream event and numerical result")

    graph = torch.cuda.CUDAGraph()
    consumer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(consumer):
        x.sin().add(2.0)
    consumer.synchronize()
    with torch.cuda.graph(graph, stream=consumer):
        replayed = x.sin().add(2.0)
    x.copy_(x_cpu.mul(0.25))
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed.cpu(), x_cpu.mul(0.25).sin().add(2.0),
                               atol=2e-6, rtol=2e-6)
    print("PASS Python CUDA Graph capture, replay and updated inputs")


def convolution(training_in, weights, output_gradient, *, use_cudnn=False):
    if use_cudnn:
        y = torch.ops.aten.cudnn_convolution.default(training_in, weights,
                                                    [1, 1], [1, 1], [1, 1], 1,
                                                    False, False, False)
    else:
        y = torch.nn.functional.conv2d(training_in, weights, padding=1)
    grad = torch.autograd.grad(y, (training_in, weights), output_gradient)
    return y.detach(), *grad


def cudnn_inputs():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.rand(2, 3, 9, 7, generator=torch.Generator().manual_seed(17)) - 0.5
    w = torch.linspace(-0.2, 0.3, 4 * 3 * 3 * 3).reshape(4, 3, 3, 3)
    return x, w


def check_cudnn_forward():
    x, w = cudnn_inputs()
    expected = torch.nn.functional.conv2d(x, w, padding=1)
    actual = torch.ops.aten.cudnn_convolution.default(
        x.cuda(), w.cuda(), [1, 1], [1, 1], [1, 1], 1, False, False, False
    )
    if not actual.is_cuda:
        raise RuntimeError("Expected a CUDA tensor from cuDNN")
    readback = actual.cpu()
    torch.testing.assert_close(readback, expected, atol=3e-5, rtol=3e-5)
    print(f"PASS PyTorch cuDNN Backend convolution forward {actual.numel()} RTX values")


def check_cudnn():
    x, w = cudnn_inputs()
    dy = torch.linspace(0.0, 1.0, 2 * 4 * 9 * 7).reshape(2, 4, 9, 7)
    if not torch.backends.cudnn.is_acceptable(x.to("cuda")):
        raise RuntimeError("CUDA tensor is not accepted by cuDNN")
    expected = convolution(x.clone().requires_grad_(), w.clone().requires_grad_(), dy)
    actual = convolution(x.to("cuda").requires_grad_(), w.to("cuda").requires_grad_(),
                         dy.to("cuda"), use_cudnn=True)
    for got, want in zip(actual, expected):
        if not got.is_cuda:
            raise RuntimeError("Convolution output or gradient is not CUDA storage")
        torch.testing.assert_close(got.cpu(), want, atol=3e-5, rtol=3e-5)
    print("PASS Python cuDNN convolution forward and two gradients")


def check_cudnn_workers():
    x, w = cudnn_inputs()
    inputs = (x, x.flip(2) * 0.75)
    expected = tuple(torch.nn.functional.conv2d(item, w, padding=1) for item in inputs)
    workers = Barrier(len(inputs), timeout=10.0)

    def run(item):
        stream = torch.cuda.Stream()
        workers.wait()
        with torch.cuda.stream(stream):
            output = torch.ops.aten.cudnn_convolution.default(
                item.cuda(), w.cuda(), [1, 1], [1, 1], [1, 1], 1,
                False, False, False,
            )
        if not output.is_cuda:
            raise RuntimeError("Expected CUDA convolution output on the worker")
        stream.synchronize()
        return output.cpu()

    with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
        actual = tuple(pool.map(run, inputs))
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-5)
    print("PASS two Python cuDNN workers, 1008 CUDA convolution values")


def check_sdpa(backend, dtype, causal, training):
    generator = torch.Generator().manual_seed(93)
    dimensions = (1, 2, 64, 32)
    query_cpu, key_cpu, value_cpu = (
        (torch.randn(dimensions, generator=generator) * 0.25).to(dtype)
        for _ in range(3)
    )
    gradient_cpu = (torch.randn(dimensions, generator=generator) * 0.25).to(dtype)
    reference_query, reference_key, reference_value = (
        tensor.float().requires_grad_(training)
        for tensor in (query_cpu, key_cpu, value_cpu)
    )
    scores = torch.matmul(reference_query, reference_key.transpose(-2, -1))
    scores = scores * (dimensions[-1] ** -0.5)
    if causal:
        query_length, key_length = scores.shape[-2:]
        causal_mask = torch.ones((query_length, key_length), dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal_mask, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    expected_output = torch.matmul(probabilities, reference_value)
    expected = [expected_output.detach()]
    if training:
        expected_gradients = torch.autograd.grad(
            expected_output,
            (reference_query, reference_key, reference_value),
            gradient_cpu.float(),
        )
        expected.extend(expected_gradients)

    inputs = tuple(
        tensor.cuda().requires_grad_(training)
        for tensor in (query_cpu, key_cpu, value_cpu)
    )
    with sdpa_kernel(backend):
        actual_output = scaled_dot_product_attention(*inputs, is_causal=causal)
        actual = [actual_output]
        if training:
            actual.extend(torch.autograd.grad(actual_output, inputs, gradient_cpu.cuda()))

    if not all(result.is_cuda for result in actual):
        raise RuntimeError("Expected the selected SDPA backend to return CUDA tensors")
    tolerance = 2e-3 if dtype == torch.float16 else 1.5e-2
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu().float(), reference,
                                   atol=tolerance, rtol=tolerance)

    dtype_name = "fp16" if dtype == torch.float16 else "bf16"
    operation_name = "forward plus dQ/dK/dV" if training else "forward"
    causal_name = "causal" if causal else "noncausal"
    value_count = sum(result.numel() for result in actual)
    print(f"PASS PyTorch {backend.name} SDPA {dtype_name} {causal_name} {operation_name}, "
          f"CPU FP32 reference, {value_count} RTX values")


def check_svd():
    a = torch.tensor([[2., 0., 1.], [-1., 3., 0.], [0., 1., 1.],
                      [2., 0., -1.], [0., 2., 3.], [1., -2., 0.]])
    batch = torch.stack((a, a.flip(0) * 1.25))
    for dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        source = batch.to(dtype)
        if dtype.is_complex:
            source += batch.flip(2) * 0.25j
        expected = torch.linalg.svdvals(source)
        for driver in ("gesvd", "gesvdj", "gesvda"):
            u, values, vh = torch.linalg.svd(source.to("cuda"), full_matrices=False,
                                             driver=driver)
            if not all(x.is_cuda for x in (u, values, vh)):
                raise RuntimeError(f"{driver} returned a non-CUDA result")
            tol = 3e-4 if dtype in (torch.float32, torch.complex64) else 1e-8
            torch.testing.assert_close(values.cpu(), expected, atol=tol, rtol=tol)
            reconstruction = (u * values.unsqueeze(-2)) @ vh
            torch.testing.assert_close(reconstruction.cpu(), source, atol=tol, rtol=tol)
            print(f"PASS Python CUDA SVD {driver}, {dtype}")


def check_svd_workers():
    matrix = torch.tensor([[2., 0., 1.], [-1., 3., 0.], [0., 1., 1.], [2., 0., -1.]])
    inputs = (matrix, matrix.flip(0).to(torch.complex64) + 0.25j * matrix)
    expected = tuple(torch.linalg.svdvals(item) for item in inputs)
    workers = Barrier(len(inputs), timeout=10.0)

    def run(item):
        stream = torch.cuda.Stream()
        workers.wait()
        with torch.cuda.stream(stream):
            values = torch.linalg.svdvals(item.cuda(), driver="gesvdj")
        if not values.is_cuda:
            raise RuntimeError("Expected CUDA singular values on the worker")
        stream.synchronize()
        return values.cpu()

    with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
        actual = tuple(pool.map(run, inputs))
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=3e-4, rtol=3e-4)
    print("PASS two Python cuSOLVER workers, 6 CUDA singular values")


def check_solve():
    generator = torch.Generator().manual_seed(21)

    def solve(a, b, dy):
        a.requires_grad_()
        b.requires_grad_()
        result, info = torch.linalg.solve_ex(a, b, check_errors=True)
        return result.detach(), info, *torch.autograd.grad(result, (a, b), dy)

    for shape in ((7, 7), (3, 7, 7)):
        for dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
            a = torch.randn(shape, dtype=dtype, generator=generator) + 5 * torch.eye(7, dtype=dtype)
            rhs_shape = shape[:-1] + (4,)
            b = torch.randn(rhs_shape, dtype=dtype, generator=generator)
            dy = torch.randn(rhs_shape, dtype=dtype, generator=generator)
            expected = solve(a.clone(), b.clone(), dy)
            actual = solve(a.cuda(), b.cuda(), dy.cuda())
            tol = 3e-5 if dtype in (torch.float32, torch.complex64) else 1e-10
            for got, want in zip(actual, expected):
                if not got.is_cuda:
                    raise RuntimeError("Expected CUDA solve results, status and gradients")
                torch.testing.assert_close(got.cpu(), want, rtol=tol, atol=tol)
            print(f"PASS Python CUDA LU solve and gradients, {dtype}, shape {shape}")


def check_classic_blas_workers():
    generator = torch.Generator().manual_seed(37)
    inputs = tuple(tuple(torch.rand(shape, generator=generator) - 0.5
                         for shape in ((17, 13), (13, 11), (17, 11)))
                   for _ in range(2))

    def matmul(a, b, dy):
        a.requires_grad_()
        b.requires_grad_()
        output = a @ b
        return output.detach(), *torch.autograd.grad(output, (a, b), dy)

    expected = tuple(matmul(a.clone(), b.clone(), dy) for a, b, dy in inputs)
    workers = Barrier(len(inputs), timeout=10.0)

    def run(item):
        stream = torch.cuda.Stream()
        workers.wait()
        with torch.cuda.stream(stream):
            output = matmul(*(value.cuda() for value in item))
        if not all(value.is_cuda for value in output):
            raise RuntimeError("Expected CUDA matrix product and both worker gradients")
        stream.synchronize()
        return tuple(value.cpu() for value in output)

    previous_blas = torch.backends.cuda.preferred_blas_library()
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.preferred_blas_library("cublas")
        torch.backends.cuda.matmul.allow_tf32 = False
        with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
            actual = tuple(pool.map(run, inputs))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        torch.backends.cuda.preferred_blas_library(previous_blas)

    for results, references in zip(actual, expected):
        for got, want in zip(results, references):
            torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-5)
    print("PASS two Python classic cuBLAS workers, CUDA matrix products and both gradients")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("torch_prefix", type=pathlib.Path)
    parser.add_argument("--cudnn-version", type=int, default=92801)
    checks = {
        "vectors": check_vectors,
        "autograd": check_autograd,
        "streams": check_streams_and_graph,
        "svd": check_svd,
        "svd-workers": check_svd_workers,
        "solve": check_solve,
        "cudnn-forward": check_cudnn_forward,
        "cudnn-convolution": check_cudnn,
        "cudnn-workers": check_cudnn_workers,
        "classic-blas-workers": check_classic_blas_workers,
    }
    sdpa_cases = (
        ("cudnn-sdpa-fp16", torch.float16, False, False),
        ("cudnn-sdpa-fp16-causal", torch.float16, True, False),
        ("cudnn-sdpa-bf16", torch.bfloat16, False, False),
        ("cudnn-sdpa-bf16-causal", torch.bfloat16, True, False),
        ("cudnn-sdpa-fp16-training", torch.float16, False, True),
        ("cudnn-sdpa-fp16-training-causal", torch.float16, True, True),
        ("cudnn-sdpa-bf16-training", torch.bfloat16, False, True),
        ("cudnn-sdpa-bf16-training-causal", torch.bfloat16, True, True),
    )
    for name, dtype, causal, training in sdpa_cases:
        checks[name] = partial(check_sdpa, SDPBackend.CUDNN_ATTENTION, dtype, causal, training)
    for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        checks[f"math-sdpa-{name}"] = partial(check_sdpa, SDPBackend.MATH, dtype, False, True)
        checks[f"math-sdpa-{name}-causal"] = partial(check_sdpa, SDPBackend.MATH, dtype, True, True)
    parser.add_argument("--case", choices=checks, action="append",
                        help="Select a case. Repeat to run several cases.")
    args = parser.parse_args()
    check_runtime(args.torch_prefix, args.cudnn_version)
    default_cases = ("vectors", "streams", "svd", "svd-workers", "cudnn-forward",
                     "autograd", "cudnn-convolution", "cudnn-workers", "classic-blas-workers",
                     "solve", "cudnn-sdpa-fp16", "cudnn-sdpa-bf16", "cudnn-sdpa-fp16-training",
                     "cudnn-sdpa-bf16-training", "cudnn-sdpa-fp16-causal", "cudnn-sdpa-bf16-causal",
                     "cudnn-sdpa-fp16-training-causal", "cudnn-sdpa-bf16-training-causal",
                     "math-sdpa-fp16-causal", "math-sdpa-bf16-causal")
    for name in args.case or default_cases:
        checks[name]()


if __name__ == "__main__":
    main()
