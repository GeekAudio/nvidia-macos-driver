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


def stable_masked_softmax(scores, valid):
    """Return zero probabilities for fully masked rows without creating NaNs."""
    valid = valid.expand_as(scores)
    fully_masked_rows = ~valid.any(dim=-1, keepdim=True)
    safe_scores = scores.masked_fill(fully_masked_rows, 0.0)
    probabilities = torch.softmax(safe_scores, dim=-1)
    probabilities = probabilities.masked_fill(fully_masked_rows, 0.0)
    return probabilities, fully_masked_rows


def check_cudnn_sdpa_additive_mask(dtype, mask_layout):
    generator = torch.Generator().manual_seed(137)
    dimensions = (2, 2, 64, 32)
    query_cpu, key_cpu, value_cpu = (
        (torch.randn(dimensions, generator=generator) * 0.25).to(dtype)
        for _ in range(3)
    )
    gradient_cpu = (torch.randn(dimensions, generator=generator) * 0.25).to(dtype)

    query_positions = torch.arange(64, dtype=torch.float32).reshape(64, 1)
    key_positions = torch.arange(64, dtype=torch.float32).reshape(1, 64)
    base_mask = torch.sin(query_positions * 0.13 + key_positions * 0.07) * 0.8
    base_mask = base_mask.masked_fill((query_positions + key_positions) % 7 == 0,
                                      float("-inf"))
    if mask_layout == "broadcast":
        mask_cpu = base_mask.reshape(1, 1, 64, 64)
    elif mask_layout == "per-head":
        second_head = base_mask.flip(-1) * 0.75 + 0.125
        first_batch = torch.stack((base_mask, second_head))
        mask_cpu = torch.stack((first_batch, first_batch.roll(9, dims=-1)))
    elif mask_layout == "boolean":
        mask_cpu = torch.isfinite(base_mask)
    elif mask_layout in ("mixed-row", "all-blocked-batch"):
        mask_cpu = base_mask.expand(2, 2, 64, 64).clone()
        if mask_layout == "mixed-row":
            mask_cpu[0, 0, 0, :] = float("-inf")
        else:
            mask_cpu[0, :, :, :] = float("-inf")
    else:
        raise ValueError(f"Unsupported additive-mask layout: {mask_layout}")
    if mask_cpu.dtype != torch.bool:
        mask_cpu = mask_cpu.to(dtype)

    reference_query, reference_key, reference_value = (
        tensor.float().requires_grad_()
        for tensor in (query_cpu, key_cpu, value_cpu)
    )
    scores = torch.matmul(reference_query, reference_key.transpose(-2, -1))
    scores = scores * (dimensions[-1] ** -0.5)
    if mask_cpu.dtype == torch.bool:
        scores = scores.masked_fill(~mask_cpu, float("-inf"))
        valid = mask_cpu
    else:
        scores = scores + mask_cpu.float()
        valid = torch.isfinite(mask_cpu)
    probabilities, fully_masked_rows = stable_masked_softmax(scores, valid)
    expected_output = torch.matmul(probabilities, reference_value)
    expected_gradients = torch.autograd.grad(
        expected_output,
        (reference_query, reference_key, reference_value),
        gradient_cpu.float(),
    )

    inputs = tuple(
        tensor.cuda().requires_grad_()
        for tensor in (query_cpu, key_cpu, value_cpu)
    )
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        actual_output = scaled_dot_product_attention(
            *inputs, attn_mask=mask_cpu.cuda(), is_causal=False
        )
        actual_gradients = torch.autograd.grad(
            actual_output, inputs, gradient_cpu.cuda()
        )

    actual = (actual_output, *actual_gradients)
    if not all(result.is_cuda for result in actual):
        raise RuntimeError("CUDNN_ATTENTION additive mask returned a non-CUDA result")
    actual_cpu = tuple(result.detach().cpu().float() for result in actual)
    blocked = fully_masked_rows.squeeze(-1)
    if any(torch.count_nonzero(result[blocked]) != 0 for result in actual_cpu[:2]):
        raise RuntimeError("CUDNN_ATTENTION did not zero output and dQ on fully masked rows")
    if mask_layout == "all-blocked-batch" and any(
            torch.count_nonzero(result[0]) != 0 for result in actual_cpu):
        raise RuntimeError("CUDNN_ATTENTION returned nonzero values for an all-blocked batch")
    tolerance = 4e-4 if dtype == torch.float16 else 2.5e-3
    expected = (expected_output.detach(), *expected_gradients)
    for result, reference in zip(actual_cpu, expected):
        torch.testing.assert_close(result, reference, atol=tolerance, rtol=tolerance)

    dtype_name = "fp16" if dtype == torch.float16 else "bf16"
    value_count = sum(result.numel() for result in actual)
    print(f"PASS PyTorch CUDNN_ATTENTION SDPA {dtype_name} attention mask {mask_layout} "
          f"forward plus dQ/dK/dV, CPU FP32 reference, {value_count} RTX values")


def check_cudnn_sdpa_dropout(dtype, causal, *, capture=False, dropout_probability=0.25,
                            additive_mask=False, fully_masked_row=False):
    keep_scale = 1.0 / (1.0 - dropout_probability)
    seed = 417
    dimensions = (1, 2, 64, 64)
    generator = torch.Generator().manual_seed(97)
    query_cpu = (torch.randn(dimensions, generator=generator) * 0.25).to(dtype)
    key_cpu = (torch.randn(dimensions, generator=generator) * 0.25).to(dtype)
    value_cpu = (torch.eye(64).reshape(1, 1, 64, 64)
                 .expand(dimensions).contiguous().to(dtype))
    gradient_cpu = (torch.randn(dimensions, generator=generator) * 0.25).to(dtype)
    query_device, key_device, value_device = (
        tensor.cuda() for tensor in (query_cpu, key_cpu, value_cpu)
    )
    gradient_device = gradient_cpu.cuda()

    reference_query, reference_key, reference_value = (
        tensor.float().requires_grad_()
        for tensor in (query_cpu, key_cpu, value_cpu)
    )
    scores = torch.matmul(reference_query, reference_key.transpose(-2, -1)) * (64 ** -0.5)
    valid = torch.ones((64, 64), dtype=torch.bool)
    mask_device = None
    if additive_mask:
        positions = torch.arange(64, dtype=torch.float32)
        bias = torch.sin(positions[:, None] * 0.11 + positions[None, :] * 0.17)
        valid = (positions[:, None] + positions[None, :]) % 7 != 0
        if fully_masked_row:
            valid[0, :] = False
        bias = bias.masked_fill(~valid, float("-inf")).to(dtype)
        scores = scores + bias.float()
        mask_device = bias.cuda()
    elif fully_masked_row:
        raise ValueError("A fully masked dropout row requires an additive attention mask")
    if causal:
        valid = valid.tril()
        scores = scores.masked_fill(~valid, float("-inf"))
    valid = valid.reshape(1, 1, 64, 64).expand_as(scores)
    probabilities, _ = stable_masked_softmax(scores, valid)

    def infer_mask(output):
        gain = torch.zeros_like(output)
        gain[valid] = output[valid] * (1.0 - dropout_probability) / probabilities[valid]
        if not torch.isfinite(gain[valid]).all():
            raise RuntimeError("CUDNN_ATTENTION dropout output has a non-finite keep ratio")
        keep_mask = (gain > 0.5) & valid
        torch.testing.assert_close(gain[valid], keep_mask[valid].float(),
                                   atol=0.12, rtol=0.12)
        if not keep_mask.any() or keep_mask.sum() == valid.sum():
            raise RuntimeError("CUDNN_ATTENTION dropout did not produce kept and dropped entries")
        if torch.count_nonzero(output[~valid]) != 0:
            raise RuntimeError("CUDNN_ATTENTION dropout changed a causally masked entry")
        return keep_mask

    def run_training_cuda():
        inputs = tuple(tensor.detach().requires_grad_()
                       for tensor in (query_device, key_device, value_device))
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            output = scaled_dot_product_attention(
                *inputs, attn_mask=mask_device, is_causal=causal, dropout_p=dropout_probability
            )
            gradients = torch.autograd.grad(output, inputs, gradient_device)
        if not all(result.is_cuda for result in (output, *gradients)):
            raise RuntimeError("CUDNN_ATTENTION dropout returned a non-CUDA result")
        return output, gradients

    def read_training_result(output, gradients):
        output_cpu = output.detach().float().cpu()
        gradients_cpu = tuple(gradient.detach().float().cpu() for gradient in gradients)
        return output_cpu, gradients_cpu, infer_mask(output_cpu)

    device = torch.cuda.current_device()
    cuda_generator = torch.cuda.default_generators[device]
    with torch.random.fork_rng(devices=[device]):
        graph = None
        if capture:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run_training_cuda()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured_result = run_training_cuda()

        def run_training_forward():
            if graph is None:
                return read_training_result(*run_training_cuda())
            graph.replay()
            return read_training_result(*captured_result)

        torch.cuda.manual_seed(seed)
        first_output, first_gradients, first_mask = run_training_forward()
        expected_offset = probabilities.numel()
        if cuda_generator.get_offset() != expected_offset:
            raise RuntimeError("CUDNN_ATTENTION dropout reserved the wrong number of RNG values")
        advanced_output, advanced_gradients, advanced_mask = run_training_forward()
        if cuda_generator.get_offset() != 2 * expected_offset:
            raise RuntimeError("CUDNN_ATTENTION dropout did not advance the RNG offset again")

        torch.cuda.manual_seed(seed)
        repeated_output, repeated_gradients, repeated_mask = run_training_forward()

        torch.cuda.manual_seed(seed)
        cuda_generator.set_offset(4)
        shifted_output, shifted_gradients, shifted_mask = run_training_forward()

    if torch.equal(first_mask, advanced_mask):
        raise RuntimeError("Consecutive CUDNN_ATTENTION dropout calls reused a Philox mask")
    if not torch.equal(first_mask, repeated_mask):
        raise RuntimeError("Resetting the CUDA seed did not reproduce the cuDNN dropout mask")
    if torch.equal(first_mask, shifted_mask):
        raise RuntimeError("Advancing the CUDA generator did not change the cuDNN dropout mask")
    if torch.equal(first_output, advanced_output) or torch.equal(first_output, shifted_output):
        raise RuntimeError("Changed cuDNN dropout masks did not change the attention output")
    tolerance = 2e-3 if dtype == torch.float16 else 1.5e-2
    torch.testing.assert_close(repeated_output, first_output, atol=tolerance, rtol=tolerance)
    for repeated, first in zip(repeated_gradients, first_gradients):
        torch.testing.assert_close(repeated, first, atol=tolerance, rtol=tolerance)

    gradient_tolerance = 3e-4 if dtype == torch.float16 else 2e-3
    samples = ((first_output, first_gradients, first_mask),
               (advanced_output, advanced_gradients, advanced_mask),
               (shifted_output, shifted_gradients, shifted_mask))
    for index, (output, gradients, mask) in enumerate(samples):
        expected_output = (probabilities * mask.float() * keep_scale) @ reference_value
        expected_gradients = torch.autograd.grad(
            expected_output, (reference_query, reference_key, reference_value),
            gradient_cpu.float(), retain_graph=index < len(samples) - 1)
        torch.testing.assert_close(output, expected_output.detach(),
                                   atol=tolerance, rtol=tolerance)
        for actual, expected in zip(gradients, expected_gradients):
            torch.testing.assert_close(actual, expected, atol=gradient_tolerance,
                                       rtol=gradient_tolerance)

    dtype_name = "fp16" if dtype == torch.float16 else "bf16"
    causal_name = "causal" if causal else "noncausal"
    execution = "CUDA Graph replay" if capture else "eager"
    if fully_masked_row:
        mask_name = " with additive -inf fully masked row"
    else:
        mask_name = " with additive mask" if additive_mask else ""
    print(f"PASS PyTorch CUDNN_ATTENTION SDPA {dtype_name} {causal_name} dropout forward, "
          f"dQ/dK/dV CPU oracle, seeded masks and generator advance ({execution}{mask_name})")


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
    for name, dtype, mask_layout in (
        ("cudnn-sdpa-fp16-mask-broadcast", torch.float16, "broadcast"),
        ("cudnn-sdpa-bf16-mask-broadcast", torch.bfloat16, "broadcast"),
        ("cudnn-sdpa-fp16-mask-per-head", torch.float16, "per-head"),
        ("cudnn-sdpa-bf16-mask-per-head", torch.bfloat16, "per-head"),
        ("cudnn-sdpa-fp16-mask-boolean", torch.float16, "boolean"),
        ("cudnn-sdpa-bf16-mask-boolean", torch.bfloat16, "boolean"),
    ):
        checks[name] = partial(check_cudnn_sdpa_additive_mask, dtype, mask_layout)
    for name, dtype, pattern in (
        ("cudnn-sdpa-fp16-fully-masked-row", torch.float16, "mixed-row"),
        ("cudnn-sdpa-bf16-fully-masked-row", torch.bfloat16, "mixed-row"),
        ("cudnn-sdpa-fp16-all-blocked-batch", torch.float16, "all-blocked-batch"),
        ("cudnn-sdpa-bf16-all-blocked-batch", torch.bfloat16, "all-blocked-batch"),
    ):
        checks[name] = partial(check_cudnn_sdpa_additive_mask, dtype, pattern)
    for name, dtype, causal in (
        ("cudnn-sdpa-fp16-dropout", torch.float16, False),
        ("cudnn-sdpa-fp16-dropout-causal", torch.float16, True),
        ("cudnn-sdpa-bf16-dropout", torch.bfloat16, False),
        ("cudnn-sdpa-bf16-dropout-causal", torch.bfloat16, True),
    ):
        checks[name] = partial(check_cudnn_sdpa_dropout, dtype, causal)
        checks[f"{name}-capture"] = partial(
            check_cudnn_sdpa_dropout, dtype, causal, capture=True, dropout_probability=0.27)
    for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        checks[f"cudnn-sdpa-{name}-mask-dropout-capture"] = partial(
            check_cudnn_sdpa_dropout, dtype, False, capture=True, additive_mask=True)
        checks[f"cudnn-sdpa-{name}-mask-dropout-fully-masked-row"] = partial(
            check_cudnn_sdpa_dropout, dtype, False, additive_mask=True,
            fully_masked_row=True)
        checks[f"cudnn-sdpa-{name}-mask-dropout-fully-masked-row-capture"] = partial(
            check_cudnn_sdpa_dropout, dtype, False, capture=True,
            dropout_probability=0.27, additive_mask=True, fully_masked_row=True)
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
                     "cudnn-sdpa-fp16-dropout", "cudnn-sdpa-bf16-dropout",
                     "cudnn-sdpa-fp16-dropout-causal", "cudnn-sdpa-bf16-dropout-causal",
                     "cudnn-sdpa-fp16-dropout-capture", "cudnn-sdpa-bf16-dropout-capture",
                     "cudnn-sdpa-fp16-dropout-causal-capture", "cudnn-sdpa-bf16-dropout-causal-capture",
                     "cudnn-sdpa-fp16-mask-broadcast", "cudnn-sdpa-bf16-mask-broadcast",
                     "cudnn-sdpa-fp16-mask-per-head", "cudnn-sdpa-bf16-mask-per-head",
                     "cudnn-sdpa-fp16-mask-boolean", "cudnn-sdpa-bf16-mask-boolean",
                     "cudnn-sdpa-fp16-mask-dropout-capture", "cudnn-sdpa-bf16-mask-dropout-capture",
                     "cudnn-sdpa-fp16-fully-masked-row", "cudnn-sdpa-bf16-fully-masked-row",
                     "cudnn-sdpa-fp16-all-blocked-batch", "cudnn-sdpa-bf16-all-blocked-batch",
                     "cudnn-sdpa-fp16-mask-dropout-fully-masked-row",
                     "cudnn-sdpa-bf16-mask-dropout-fully-masked-row",
                     "cudnn-sdpa-fp16-mask-dropout-fully-masked-row-capture",
                     "cudnn-sdpa-bf16-mask-dropout-fully-masked-row-capture",
                     "math-sdpa-fp16-causal", "math-sdpa-bf16-causal")
    for name in args.case or default_cases:
        checks[name]()


if __name__ == "__main__":
    main()
