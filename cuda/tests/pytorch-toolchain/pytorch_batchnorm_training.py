#!/usr/bin/env python3
"""Exercise PyTorch's normal cuDNN BatchNorm2d training and autograd path."""

import argparse
import pathlib

import torch


def close(actual, expected, label, *, atol=3e-5, rtol=3e-5):
    torch.testing.assert_close(actual.cpu().double(), expected,
                               atol=atol, rtol=rtol, msg=label)


def reference_forward_and_gradients(x, weight, bias, grad_output, running_mean,
                                    running_var, *, momentum, epsilon):
    axes = (0, 2, 3)
    count = x.shape[0] * x.shape[2] * x.shape[3]
    mean = x.mean(dim=axes)
    variance = ((x - mean[None, :, None, None]) ** 2).mean(dim=axes)
    inverse_std = torch.rsqrt(variance + epsilon)
    normalized = (x - mean[None, :, None, None]) * inverse_std[None, :, None, None]
    output = (normalized * weight[None, :, None, None]
              + bias[None, :, None, None])

    grad_bias = grad_output.sum(dim=axes)
    grad_weight = (grad_output * normalized).sum(dim=axes)
    grad_input = (
        weight[None, :, None, None] * inverse_std[None, :, None, None]
        * (grad_output - grad_bias[None, :, None, None] / count
           - normalized * grad_weight[None, :, None, None] / count)
    )

    unbiased_variance = variance * count / (count - 1)
    new_running_mean = (running_mean * (1 - momentum) + mean * momentum)
    new_running_var = (running_var * (1 - momentum)
                       + unbiased_variance * momentum)
    return (output, grad_input, grad_weight, grad_bias,
            new_running_mean, new_running_var)


def check_batchnorm(memory_format, layout_name, data_type):
    seed = 4601
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (3, 4, 7, 5)
    channels = shape[1]
    epsilon = 1e-4
    momentum = 0.2
    x_cpu = (torch.randn(shape, generator=generator, dtype=torch.float32) * 0.4).to(data_type)
    grad_cpu = (torch.randn(shape, generator=generator, dtype=torch.float32) * 0.3).to(data_type)
    weight_cpu = torch.linspace(0.65, 1.35, channels)
    bias_cpu = torch.linspace(-0.2, 0.3, channels)
    running_mean_cpu = torch.linspace(-0.15, 0.15, channels)
    running_var_cpu = torch.linspace(0.8, 1.2, channels)

    expected = reference_forward_and_gradients(
        x_cpu.double(), weight_cpu.double(), bias_cpu.double(),
        grad_cpu.double(), running_mean_cpu.double(), running_var_cpu.double(),
        momentum=momentum, epsilon=epsilon,
    )
    x_device = x_cpu.to(device="cuda", memory_format=memory_format)
    grad_device = grad_cpu.to(device="cuda", memory_format=memory_format)

    # PyTorch's dispatcher returns backend index 1 for the selected cuDNN path.
    # This guards against silently measuring only its native CUDA implementation.
    probe = torch.ops.aten._batch_norm_impl_index.default(
        x_device, weight_cpu.cuda(), bias_cpu.cuda(),
        running_mean_cpu.cuda(), running_var_cpu.cuda(), True,
        momentum, epsilon, True,
    )
    backend_index = int(probe[4])
    if backend_index != 1:
        raise RuntimeError(f"expected PyTorch cuDNN backend index 1, got {backend_index}")
    del probe

    module = torch.nn.BatchNorm2d(channels, eps=epsilon, momentum=momentum,
                                  affine=True, track_running_stats=True).cuda()
    with torch.no_grad():
        module.weight.copy_(weight_cpu.cuda())
        module.bias.copy_(bias_cpu.cuda())
        module.running_mean.copy_(running_mean_cpu.cuda())
        module.running_var.copy_(running_var_cpu.cuda())
    module.train()

    x_device.requires_grad_()
    output = module(x_device)
    output.backward(grad_device)
    torch.cuda.synchronize()
    if not output.is_contiguous(memory_format=memory_format):
        raise RuntimeError(f"BatchNorm2d changed the {layout_name} output layout")
    if not x_device.grad.is_contiguous(memory_format=memory_format):
        raise RuntimeError(f"BatchNorm2d changed the {layout_name} gradient layout")

    actual_outputs = (output.detach(), x_device.grad, module.weight.grad,
                      module.bias.grad, module.running_mean,
                      module.running_var)
    labels = ("BatchNorm2d output", "input gradient", "scale gradient",
              "bias gradient", "updated running mean", "updated running variance")
    for index, (actual, reference, label) in enumerate(zip(actual_outputs, expected, labels)):
        output_type = data_type if index < 2 else torch.float32
        if actual.dtype != output_type:
            raise RuntimeError(f"{label} has dtype {actual.dtype}, expected {output_type}")
        if output_type != torch.float32:
            tolerance = 2 * torch.finfo(output_type).eps
            close(actual, reference.to(output_type).double(), label,
                  atol=tolerance, rtol=tolerance)
        else:
            close(actual, reference, label)

    precision = {torch.float16: "FP16", torch.bfloat16: "BF16"}.get(data_type)
    test_name = f"{precision} {layout_name}" if precision else layout_name
    print(f"PASS PyTorch BatchNorm2d training selected cuDNN backend ({test_name}), "
          f"{output.numel()} output values, input/scale/bias gradients, "
          "updated running statistics, CPU float64 oracle")


def check_bf16_backend_selection():
    cudnn = torch._C._BatchNormBackend.Cudnn
    native = torch._C._BatchNormBackend.Native
    affine = torch.empty(4, dtype=torch.float32, device="cuda")
    narrow_bias = torch.empty(4, dtype=torch.bfloat16, device="cuda")
    cases = (
        ("rank-4 training", (3, 4, 7, 5), affine, True, cudnn),
        ("rank-4 inference", (3, 4, 7, 5), affine, False, native),
        ("rank-3 training", (3, 4, 7), affine, True, native),
        ("rank-5 training", (3, 4, 2, 7, 5), affine, True, native),
        ("BF16 bias", (3, 4, 7, 5), narrow_bias, True, native),
    )
    for label, shape, bias, training, expected in cases:
        data = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
        actual = torch._C._select_batch_norm_backend(
            data, affine, bias, affine, affine, training, 1e-4,
        )
        if actual != expected:
            raise RuntimeError(f"BF16 {label} selected {actual}, expected {expected}")
    no_affine = torch.ops.aten._batch_norm_impl_index.default(
        torch.zeros((3, 4, 7, 5), dtype=torch.bfloat16, device="cuda"),
        None, None, None, None, True, 0.2, 1e-4, True,
    )
    if int(no_affine[4]) != 0 or no_affine[0].dtype != torch.bfloat16:
        raise RuntimeError("BF16 training without affine tensors must retain the native path")
    print("PASS PyTorch BF16 BatchNorm selects cuDNN only for validated training configurations")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("torch_prefix", type=pathlib.Path)
    parser.add_argument("--cudnn-version", type=int, default=92801)
    data_types = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    parser.add_argument("--dtype", choices=data_types, default="fp32",
                        help="Data tensor type. Parameters and statistics use FP32.")
    args = parser.parse_args()

    torch_origin = pathlib.Path(torch._C.__file__).resolve()
    if args.torch_prefix.resolve() not in torch_origin.parents:
        raise RuntimeError(f"unexpected PyTorch extension at {torch_origin}")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch did not expose a CUDA device")
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor) != (8, 6):
        raise RuntimeError(f"unexpected CUDA device {device.name}")
    if torch.backends.cudnn.version() != args.cudnn_version:
        raise RuntimeError("unexpected cuDNN version")
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.allow_tf32 = False

    data_type = data_types[args.dtype]
    if data_type == torch.bfloat16:
        check_bf16_backend_selection()
    check_batchnorm(torch.contiguous_format, "contiguous", data_type)
    check_batchnorm(torch.channels_last, "channels-last", data_type)


if __name__ == "__main__":
    main()
