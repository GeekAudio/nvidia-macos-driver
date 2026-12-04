# Device global symbol regression

[简体中文](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/tests/device_globals/README.zh-CN.md)

`device_globals_probe.ptx` is a minimal native `sm_86` module with an
initialized writable `.global`, an initialized `.const`, and a kernel that
reads and updates them. From the unpacked SDK directory, build its cubin with the SDK's `ptxjit`
helper and an x86-64 CUDA 12.9 `libnvJitLink.so.12`:

```sh
PTXJIT=/path/to/sdk/bin/ptxjit \
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./tests/device_globals/build_probe.sh /tmp/device_globals.sm_86.cubin
```

The build checks the PTX-to-cubin path only. Loading the cubin and observing
its device globals requires an NVIDIA GPU and a renderer with module-global
relocation support.

`driver_device_globals.c` imports that cubin directly through the existing
Driver API, resolves `device_globals_probe`, and launches it twice. The kernel
reports the writable and constant initial values, then increments the
writable value. Build the host probe against the SDK and run it with the cubin:

```sh
CUDA_SDK_BIN=/path/to/sdk/bin
./tests/device_globals/build_driver_probe.sh \
  "$CUDA_SDK_BIN" /tmp/driver_device_globals
/tmp/driver_device_globals /tmp/device_globals.sm_86.cubin
```

The RTX 3080 returned `{7, 5, 8}` on the first launch and `{8, 5, 9}` on
the second. This isolates module import, global/constant use, and persistent
device mutation from the CUDA Runtime symbol APIs.

On a renderer with `nvmtl_nvk_cuda_module_global_v1`, append `--address-api`
to the Driver probe. This tests lookup by name before function resolution,
address and size queries, partial writes, copies from constant memory, and
cleanup when the module unloads.

Use `--library-address-api` to run the same checks through CUDA 12
`cuLibraryLoadData`, `cuLibraryGetGlobal`, and `cuLibraryUnload`.

`runtime_device_globals.cu` checks compiler-generated host registration,
symbol addresses and sizes, synchronous and asynchronous copies with nonzero
offsets, stream ordering, and kernel access. Configure the CUDA 12.9 headers,
LLVM and linking tools as described in the [SDK compiler guide](../../README.md).
Build and run the Runtime probe against the same SDK and renderer:

```sh
"$CUDA_SDK_BIN/compile-cu-object" -c ./tests/device_globals/runtime_device_globals.cu \
  -o /tmp/runtime_device_globals.o
clang++ /tmp/runtime_device_globals.o -L"$CUDA_SDK_BIN" -lcudart_nvk \
  -Wl,-rpath,"$CUDA_SDK_BIN" -o /tmp/runtime_device_globals
/tmp/runtime_device_globals
```

To test the per-thread default stream ABI, add
`-D__CUDA_API_PER_THREAD_DEFAULT_STREAM` to the CUDA compile command. A
successful run in either mode prints:

```text
PASS device globals: symbol addresses, sizes, sync/async copies, and kernel access
```
