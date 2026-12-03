import argparse
from concurrent.futures import ThreadPoolExecutor
import pathlib
from threading import Barrier

import torch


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
        "cudnn-forward": check_cudnn_forward,
        "cudnn-convolution": check_cudnn,
        "cudnn-workers": check_cudnn_workers,
    }
    parser.add_argument("--case", choices=checks, action="append",
                        help="Select a case. Repeat to run several cases.")
    args = parser.parse_args()
    check_runtime(args.torch_prefix, args.cudnn_version)
    default_cases = ("vectors", "streams", "svd", "svd-workers", "cudnn-forward",
                     "autograd", "cudnn-convolution", "cudnn-workers")
    for name in args.case or default_cases:
        checks[name]()


if __name__ == "__main__":
    main()
