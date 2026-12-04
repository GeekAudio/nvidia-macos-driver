# Porting Hackintosh-cuda to more NVIDIA GPUs

[简体中文](#简体中文)

This guide covers local LLM inference on x86-64 macOS. The port has four parts:
a working macOS kernel driver, an NVK renderer, CUDA Driver/Runtime and
library code, and a llama.cpp backend with device code for the target GPU.
Use the [compatibility list](INFERENCE-COMPATIBILITY.md) to check the exact
board, OS and workload already tested.

[Choose a route](#choose-the-porting-scope) · [Collect hardware details](#collect-hardware-and-build-details) · [Get a cubin](#build-a-test-image) · [Test on hardware](#port-and-test-in-order) · [Build llama.cpp](#verify-the-llamacpp-backend-and-model) · [Diagnose failures](#diagnose-the-first-failure) · [Report and package](#report-and-package)

## Choose the porting scope

Identify the board by its PCI vendor/device ID, VRAM, and subsystem ID if
available. Use NVIDIA's GPU table to find its compute capability. For
example, 8.9 maps to the native target `sm_89` and the virtual target
`compute_89`. A cubin contains native GPU code. PTX is an input to a
compiler or JIT. A fatbin can contain several cubin and PTX images.
Keep any compiler architecture suffix in the build record.
[NVIDIA GPU table](https://developer.nvidia.com/cuda/gpus) ·
[Legacy GPUs](https://developer.nvidia.com/cuda/gpus/legacy) ·
[NVCC target options](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)

| Situation | Start here |
| --- | --- |
| Driver cannot initialize the card, or NVK cannot create a compute context | Check the NVIDIA macOS driver and NVK first. The board needs a compute queue, buffer device addresses and `VK_NVX_binary_import`. [Vulkan extension](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NVX_binary_import.html) |
| New PCI ID with an existing native target | Confirm the device ID mapping. Test the existing target images on the new board before rebuilding them. Record the board and VRAM variant separately. |
| New native target, including another SM in the same major version | Start with a cubin compiled for the exact SM. NVIDIA's binary-compatibility rules describe its CUDA stack. Verify any reuse separately through NVK and the SDK's exact-target loader. |
| Family-specific or architecture-specific target such as one ending in `a` or `f` | Verify compiler support, device eligibility, ELF representation and runtime selection together. The numeric settings below apply to targets without a suffix. |

[NVIDIA binary and PTX compatibility rules](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#binary-compatibility)

## Collect hardware and build details

From the repository root on the Intel Mac, use Bash and capture the versions
before changing the build. Use the NVIDIA section of the display report and
cross-check its PCI ID against your hardware inventory. Keep subsystem vendor
and device IDs separately from PCI bus location.

```bash
sw_vers
uname -m
LC_ALL=C system_profiler SPDisplaysDataType -detailLevel mini |
  sed -n -E '/^[[:space:]]*(Chipset Model|Vendor|Device ID|Revision ID|VRAM.*):/p'
kmutil showloaded --list-only 2>/dev/null | grep -Ei 'nullmoth|nvidia'
xcode-select -p
clang --version
python3 --version
git rev-parse HEAD
```

Prepare Xcode Command Line Tools and a
[Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers)
checkout. Set `VULKAN_HEADERS` to its `include` directory. Select a known
working [NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver)
for the board. Obtain the candidate NVK dylib from a verified SDK or
diagnostic archive. Record the driver version, kext bundle IDs, NVK revision
and renderer SHA-256. If testing two renderers, keep the driver, SDK and
test image fixed so that the result isolates the renderer change.

Set the target before running the remaining commands in the same shell.
The example selects Ada. For Ampere or Blackwell use the values in their
respective rows. For a new architecture, complete the [source changes](#extend-the-sdk-for-a-new-target)
before relying on the build flags.

| Board example | PCI vendor:device | `TARGET` | `VIRTUAL_TARGET` |
| --- | --- | --- | --- |
| RTX 3080 10 GB | `10de:2206` | `sm_86` | `compute_86` |
| RTX 4060 Ti | `10de:2803` or `10de:2805` | `sm_89` | `compute_89` |
| RTX 5080 16 GB | `10de:2c02` | `sm_120` | `compute_120` |
| RTX 5060 8 GB | `10de:2f06` | `sm_120` | `compute_120` |

```bash
export TARGET=sm_89
export VIRTUAL_TARGET=compute_89
export VULKAN_HEADERS=/path/to/Vulkan-Headers/include

build_rel="build/port-$TARGET"
out="$PWD/cuda/$build_rel"
mkdir -p "$out/kernels" "$out/logs"
make -C cuda KERNEL_SM="${TARGET#sm_}" OUT="$build_rel" \
  "$build_rel/vector_add" "$build_rel/cubin_elf_test" \
  "$build_rel/runtime_vector_add" "$build_rel/generic_address_spaces" \
  "$build_rel/ptxjit" "$build_rel/make_nvfatbin"
CUBIN="$out/kernels/vector_add.$TARGET.cubin"
FATBIN="$out/kernels/vector_add.$TARGET.nvfatbin"
```

`KERNEL_SM` selects packaged cuBLAS and cuBLASLt filenames and the
Runtime registration target before device initialization. After the
Driver identifies the GPU, its mapped SM selects native images and the JIT
target. Use a fresh output directory for each architecture. The current
Makefile accepts 86, 89 and 120. Its general `make test` target uses many
`sm_86` fixtures, so use the named diagnostics for new GPUs.

## Build a test image

### Inspect a supplied image

Use the test archive's `tools/extract-cubin.py`, or from the checkout run
`cuda/extract-cubin.py`. The tool scans standalone cubins and Base64
downloads. Use an entry name and SHA-256 to disambiguate images in an
extracted directory. A DLL, dylib, ELF executable or fatbin with embedded
device images needs a container-aware tool such as `cuobjdump` on a CUDA
build host. Treat a third-party application kernel as an import sample unless
its launch ABI and data layout are documented.

```bash
input=/path/to/vector_add.cubin
python3 cuda/extract-cubin.py "$input" --sm "$TARGET" --entry vector_add -o "$CUBIN"
"$out/cubin_elf_test" "$CUBIN"
shasum -a 256 "$CUBIN"
```

The ELF must be 64-bit little-endian CUDA. The physical SM is the low byte
of `e_flags` in ELF ABI 7 and bits 8–15 in ABI 8. The virtual-SM field is
separate. Record both fields if diagnosing a renderer mismatch. Generate an
actual new cubin for a different physical SM. Editing the header or the
filename leaves the embedded instructions unchanged.

### Compile from CUDA source with NVCC

Use a build host with a toolkit that lists the target. The compile step can
run without a GPU. Run from a checkout of the same source revision and copy
the resulting image to `$CUBIN` on the test Mac.

```bash
nvcc --version
nvcc --list-gpu-code
nvcc --list-gpu-arch
nvcc --gpu-architecture="$TARGET" --cubin cuda/kernels/vector_add.cu \
  -o "vector_add.$TARGET.cubin"
nvcc --gpu-architecture="$VIRTUAL_TARGET" --ptx cuda/kernels/vector_add.cu \
  -o "vector_add.$VIRTUAL_TARGET.ptx"
cuobjdump --dump-elf "vector_add.$TARGET.cubin"
shasum -a 256 "vector_add.$TARGET.cubin"
```

### Link repository PTX with nvJitLink on Intel macOS

The following route uses NVIDIA's x86-64 nvJitLink 12.9.86 through the SDK
bridge. The cache helper verifies the official wheel and extracted library.
Use `--wheel /path/to/wheel.whl` with that helper for an offline cache.
The input here is the repository's own `vector_add.ptx`.

```bash
bash cuda/kernels/cache-nvjitlink.sh
export NVJITLINK="$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"
"$out/ptxjit" --arch="$TARGET" "$NVJITLINK" cuda/kernels/vector_add.ptx "$CUBIN"
python3 cuda/extract-cubin.py "$CUBIN" --sm "$TARGET" --entry vector_add
```

If linking rejects the PTX target, version, or instructions, build from the
original `.cu` with NVCC or NVRTC. When auditing PTX retargets, keep the
source and modified PTX hashes, compiler build, new cubin hash and required
entries together. A matching entry name establishes symbol presence. Check
parameter metadata, device symbols and numerical output separately.

### Compile locally with NVRTC

Use the developer SDK's [NVRTC setup](README.md#compile-cuda-c-at-runtime).
Set `NVK_CUDA_SDK` to the extracted developer SDK directory containing
`bin/cache-nvrtc` and `bin/libnvrtc_nvk.dylib`. This example prepares the
worker inputs, queries the supported numeric architectures, prints the
compile log and emits the exact compiled bytes. A native `sm_*` argument
emits a cubin. A virtual `compute_*` argument emits PTX, with its trailing
NUL removed for use as a text file. The same client accepts additional
NVRTC flags after the output filename.

```bash
: "${NVK_CUDA_SDK:?Set NVK_CUDA_SDK to the extracted developer SDK}"
"$NVK_CUDA_SDK/bin/cache-nvrtc"
cat >"$out/nvrtc-emit.py" <<'PY'
import ctypes as c
from pathlib import Path
import sys

dylib, target, source, output, *flags = sys.argv[1:]
api = c.CDLL(dylib)
handle = c.c_void_p
signatures = {
    "GetErrorString": (c.c_char_p, [c.c_int]),
    "GetNumSupportedArchs": (c.c_int, [c.POINTER(c.c_int)]),
    "GetSupportedArchs": (c.c_int, [c.POINTER(c.c_int)]),
    "CreateProgram": (c.c_int, [c.POINTER(handle), c.c_char_p, c.c_char_p,
                              c.c_int, c.c_void_p, c.c_void_p]),
    "CompileProgram": (c.c_int, [handle, c.c_int, c.POINTER(c.c_char_p)]),
    "DestroyProgram": (c.c_int, [c.POINTER(handle)]),
}
for prefix in ("PTX", "CUBIN", "ProgramLog"):
    signatures["Get" + prefix + "Size"] = (c.c_int, [handle, c.POINTER(c.c_size_t)])
    signatures["Get" + prefix] = (c.c_int, [handle, c.c_char_p])
for name, (result, args) in signatures.items():
    function = getattr(api, "nvrtc" + name)
    function.restype, function.argtypes = result, args

def check(result):
    if result:
        raise SystemExit(api.nvrtcGetErrorString(result).decode())

def fetch(program, kind):
    size = c.c_size_t()
    check(getattr(api, "nvrtcGet" + kind + "Size")(program, c.byref(size)))
    buffer = c.create_string_buffer(size.value)
    check(getattr(api, "nvrtcGet" + kind)(program, buffer))
    return buffer.raw

count = c.c_int()
check(api.nvrtcGetNumSupportedArchs(c.byref(count)))
archs = (c.c_int * count.value)()
check(api.nvrtcGetSupportedArchs(archs))
if int(target.split("_", 1)[1]) not in archs:
    raise SystemExit(f"{target} unavailable in NVRTC: {list(archs)}")
source = Path(source)
program = handle()
check(api.nvrtcCreateProgram(c.byref(program), source.read_bytes(),
                             source.name.encode(), 0, None, None))
try:
    options = [f"--gpu-architecture={target}", *flags]
    argv = (c.c_char_p * len(options))(*(option.encode() for option in options))
    result = api.nvrtcCompileProgram(program, len(options), argv)
    log = fetch(program, "ProgramLog").rstrip(b"\0")
    if log:
        print(log.decode(errors="replace"), file=sys.stderr)
    check(result)
    image = fetch(program, "PTX" if target.startswith("compute_") else "CUBIN")
    Path(output).write_bytes(image.removesuffix(b"\0") if target.startswith("compute_") else image)
finally:
    check(api.nvrtcDestroyProgram(c.byref(program)))
PY
python3 "$out/nvrtc-emit.py" "$NVK_CUDA_SDK/bin/libnvrtc_nvk.dylib" \
  "$TARGET" cuda/kernels/vector_add.cu "$CUBIN"
python3 cuda/extract-cubin.py "$CUBIN" --sm "$TARGET" --entry vector_add
```

Use Python 3.9 or later for this snippet. Supply matching CUDA compiler
headers to NVRTC when the source includes CUDA types such as FP16 and BF16.
The NVIDIA macOS developer tools provide host-side profiling for supported
targets.
[NVRTC API](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html) ·
[NVIDIA developer tools for Mac hosts](https://developer.nvidia.com/nvidia-cuda-toolkit-13_4_0-developer-tools-mac-hosts)

## Port and test in order

### First hardware test

Keep the installed driver in place and select the renderer for the test
process. Set the candidate path to the extracted renderer. This probe
reports the GPU chosen by the SDK. Confirm the name, VRAM and capability
against the physical board. Treat an absent `Compute capability` line as an
incomplete capability check even when the probe exits 0.

```bash
candidate_renderer=/path/to/extracted/renderer/libvulkan_nouveau.dylib
export CUDA_VK_ICD_LIBRARY="$candidate_renderer"
shasum -a 256 "$CUDA_VK_ICD_LIBRARY" "$CUBIN"

run_log() {
  local log="$1" result=0
  shift
  "$@" >"$log" 2>&1 || result=$?
  printf '\nexit=%s\n' "$result" >>"$log"
  cat "$log"
  return "$result"
}

run_log "$out/logs/probe.log" "$out/vector_add" --probe
run_log "$out/logs/import.log" "$out/vector_add" --import-only "$CUBIN" vector_add
run_log "$out/logs/vector-file.log" "$out/vector_add" "$CUBIN"
run_log "$out/logs/vector-memory.log" "$out/vector_add" --memory "$CUBIN"
```

Import-only should resolve the entry after `cuModuleLoad`. Each execution
test must print `PASS vector_add` for 1, 64, 65 and 4099 elements and exit 0.
It compares all results to the CPU reference and checks both guard words.
For a test-only community cubin with a different signature, substitute its
entry in `--import-only` and keep the execution tests on the project's vector
fixture. On a multi-GPU machine, retain the selected GPU identity with every
result.

### Compare system and candidate NVK

Explicitly select both renderer paths. An SDK found next to a renderer can
use it by default. Verify the path of the library that dyld actually loaded,
and compare the same image and entry under both renderers.

```bash
system_renderer=/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
for label in system candidate; do
  renderer="$system_renderer"
  if [ "$label" = candidate ]; then renderer="$candidate_renderer"; fi
  shasum -a 256 "$renderer" >"$out/logs/$label-renderer.sha256" || continue
  CUDA_VK_ICD_LIBRARY="$renderer" DYLD_PRINT_LIBRARIES=1 \
    run_log "$out/logs/$label-probe.log" "$out/vector_add" --probe || continue
  CUDA_VK_ICD_LIBRARY="$renderer" \
    run_log "$out/logs/$label-import.log" \
    "$out/vector_add" --import-only "$CUBIN" vector_add || continue
  CUDA_VK_ICD_LIBRARY="$renderer" \
    run_log "$out/logs/$label-vector.log" "$out/vector_add" "$CUBIN" || true
done
```

If only one renderer fails, compare the first Vulkan error and the cubin's
physical and virtual targets. If both fail before Vulkan import, check the
device mapping and loader selection. A/B logs should retain both hashes and
any failures. This test changes the renderer for the individual process.

### Verify fatbin, PTX JIT and Runtime

Set `NVFATBIN` to the official x86-64 library file, using the
[nvFatbin 12.9.82 setup](kernels/README.md#checked-in-fixture-provenance) if needed.
Use the successful candidate renderer selected above.

```bash
: "${NVFATBIN:?Set NVFATBIN to the x86-64 libnvfatbin.so.12}"
"$out/make_nvfatbin" "$NVFATBIN" "$CUBIN" "$FATBIN"
run_log "$out/logs/fatbin-file.log" "$out/vector_add" "$FATBIN"
run_log "$out/logs/fatbin-memory.log" "$out/vector_add" --memory "$FATBIN"
run_log "$out/logs/runtime.log" "$out/runtime_vector_add" "$CUBIN"

: "${NVJITLINK:?Set NVJITLINK to the x86-64 libnvJitLink.so.12}"
NVK_CUDA_PTXJIT="$out/ptxjit" NVK_CUDA_NVJITLINK="$NVJITLINK" \
  run_log "$out/logs/ptx-jit.log" "$out/vector_add" cuda/kernels/vector_add.ptx
```

Test compiler-generated registration as well when porting a host backend.
For containers with multiple images, test exact native selection,
compatible PTX fallback, and rejection when no compatible image is present.
The SDK prefers an exact native entry, then the highest eligible PTX
target. Verify that the selected entry header and the ELF's physical target
both match the device. Run the
[fatbin parser and loader fixtures](tests/test_module_fatbin.py) on the
build host and repeat the applicable launches on the target board.

Check [device globals](tests/device_globals/README.md) and generic shared
and local addressing before attempting the whole model. Rebuild their
images for the target, then use the matching fixture. In the following
example the repository PTX is linked for the target, and the numerical
test checks 256 values and guards.

```bash
generic="$out/kernels/generic_address_spaces.$TARGET.cubin"
"$out/ptxjit" --arch="$TARGET" "$NVJITLINK" \
  cuda/kernels/generic_address_spaces.ptx "$generic"
run_log "$out/logs/address-spaces.log" "$out/generic_address_spaces" "$generic"
```

A renderer can pass imports and still need architecture-specific compute
state. Inspect the [NVK patch](renderer/nvk-module-globals.patch) for the
generic address windows and module globals. Its SM86 window setup is an
Ampere reference. Verify those launch properties on the actual target.

## Extend the SDK for a new target

A same-target board often needs only a confirmed PCI mapping and hardware
tests. For a new SM, check each of the following in the same source
revision. Keep unknown PCI IDs visible in diagnostics. The current Driver
uses an sm_86 fallback for the original renderer probe on unmapped devices.

| Component | Code and checks |
| --- | --- |
| Device and capability | [`device_target.h`](device_target.h) maps PCI vendor/device to SM. [`device_info.c`](device_info.c) exposes capability and runtime properties. Add only confirmed IDs. Compare computed limits with Vulkan and test the GPU's actual VRAM. |
| Image and launch ABI | [`cubin_elf.h`](cubin_elf.h), [`cubin_entries.c`](cubin_entries.c) and [`cuda_subset.c`](cuda_subset.c). Verify ABI 7/8 target parsing, entry discovery, parameter layouts, device symbols and native target rejection. |
| Fatbin and JIT | [`fatbin_image.c`](fatbin_image.c), [`module_image.c`](module_image.c), [`ptx_loader.c`](ptx_loader.c), [`driver_link.c`](driver_link.c) and [`ptxjit.c`](kernels/ptxjit.c). Pass the chosen physical target to nvJitLink and verify its output. Test late Driver loading and early Runtime registration. |
| Inference libraries | [`cublas_api.c`](cublas_api.c), [`cublaslt_matmul.c`](cublaslt_matmul.c) and the [Makefile](Makefile). Rebuild the exact images used by the application. Check default image lookup in the staged layout, including relative dylib paths. |
| Application compiler | [`compile-cu-object.sh`](kernels/compile-cu-object.sh) and [llama.cpp build rules](tests/ggml-graph/build-backend.cmake). Verify the LLVM/PTX version, native image embedded in each Mach-O object, host registrations and app-specific split recipes. |

When adding a new numeric SM, update the accepted values in `Makefile`,
`nvk_cuda_supports_native_sm` in `cubin_elf.h`, and the `ptxjit --arch`
parser together. Add a PCI mapping test and verify that an image for a
different physical SM fails before it reaches NVK. The `cubin_elf_test`
fixture exercises both ELF ABI layouts. Check fatbin fallback and native
selection on the new target before changing the release packager.

## Verify inference libraries

Start with the operators the model actually uses. For llama.cpp, build
explicit cuBLAS/cuBLASLt diagnostic targets. The classic GEMM image comes
from [`tinyblas_gemm_f32.cu`](kernels/macuda/tinyblas_gemm_f32.cu).
Compile it on the NVCC build host with
`nvcc -arch="$TARGET" --cubin cuda/kernels/macuda/tinyblas_gemm_f32.cu -o "gemm.$TARGET.cubin"`
and copy it to `$out/kernels/macuda/gemm.$TARGET.cubin` on the test Mac.
For the local NVRTC route, set `CUDA_RUNTIME_INCLUDE` and
`CUDA_NVCC_INCLUDE` to the matching CUDA 12.9 runtime and compiler header
directories, then reuse the client above.

```bash
: "${CUDA_RUNTIME_INCLUDE:?Set the CUDA 12.9 runtime include directory}"
: "${CUDA_NVCC_INCLUDE:?Set the CUDA 12.9 compiler include directory}"
mkdir -p "$out/kernels/macuda"
python3 "$out/nvrtc-emit.py" "$NVK_CUDA_SDK/bin/libnvrtc_nvk.dylib" \
  "$TARGET" cuda/kernels/macuda/tinyblas_gemm_f32.cu \
  "$out/kernels/macuda/gemm.$TARGET.cubin" --std=c++14 \
  "-I$CUDA_RUNTIME_INCLUDE" "-I$CUDA_NVCC_INCLUDE"
```

```bash
make -C cuda KERNEL_SM="${TARGET#sm_}" OUT="$build_rel" \
  "$build_rel/gemm_ex" "$build_rel/cublas_gemm_batched_ex" "$build_rel/cublaslt_matmul"

mkdir -p "$out/kernels/macuda" "$out/kernels/cublaslt"
for name in gemm gemm_batched_ptrarray; do
  "$out/ptxjit" --arch="$TARGET" "$NVJITLINK" \
    "cuda/kernels/cublaslt/$name.ptx" "$out/kernels/cublaslt/$name.$TARGET.cubin"
done
for image in "$out/kernels/macuda/gemm.$TARGET.cubin" "$out/kernels/cublaslt/"*."$TARGET".cubin; do
  python3 cuda/extract-cubin.py "$image" --sm "$TARGET"
done

export NVK_CUDA_GEMM_CUBIN="$out/kernels/macuda/gemm.$TARGET.cubin"
export NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN="$out/kernels/cublaslt/gemm_batched_ptrarray.$TARGET.cubin"
export NVK_CUBLASLT_GEMM_CUBIN="$out/kernels/cublaslt/gemm.$TARGET.cubin"
run_log "$out/logs/gemm-ex.log" "$out/gemm_ex"
run_log "$out/logs/gemm-batched.log" "$out/cublas_gemm_batched_ex"
run_log "$out/logs/cublaslt.log" "$out/cublaslt_matmul"
```

If the linker rejects a library PTX, rebuild it from the matching source
and verify its ABI and entry names before substituting it. Record the
tested dtypes, layouts, transpose and batch cases, CPU-reference
tolerances, guards and return codes. Repeat with the image overrides
unset in the staged package so the shipped lookup paths are exercised.
Validate stream/event ordering and Graph behavior with the app's actual
configuration. Add cuDNN, cuFFT or other operator checks when the selected
inference workload uses them. An import count covers module creation only.

## Verify the llama.cpp backend and model

The SDK library cubins and the cubins embedded in `libggml-cuda.dylib` are
separate. Rebuild the backend from the pinned llama.cpp source and check
its embedded images before running a GGUF model. The inference packager
accepts the validated RTX 3080 SDK plus an optional `sm_120` profile. The
b12921 compiler recipe supports `sm_86`, `sm_89`, and `sm_120`. The plain
`sm_120` backend uses the upstream generic FP4 path.

On the build host, set `GGML_SOURCE_DIR` to the pinned llama.cpp tree's
`ggml` directory, `GGML_BASE_DYLIB` to its matching host library, and
`NVK_CUDA_SDK_BIN` to the target-specific Driver/Runtime/cuBLAS binary
directory. Set the LLVM/CUDA toolchain and official cuBLAS/NVML header
paths described in the [backend build guide](tests/ggml-graph/README.md#building-the-upstream-backend).
The following checkout build uses the previously built diagnostic tools.
If using a separate target SDK, set `NVK_CUDA_SDK_BIN` to its `bin` directory
and use the corresponding tools. The LLVM/CUDA inputs from the backend build
guide must be available to the build processes.

```bash
export NVK_CUDA_SDK_BIN="$out"
export PTXJIT="$out/ptxjit"
export MAKE_NVFATBIN="$out/make_nvfatbin"
export ENTRY_CHECKER="$PWD/cuda/kernels/verify_host_entries.py"
export NVJITLINK NVFATBIN
cmake -S cuda/tests/ggml-graph -B "$out/ggml" \
  -DBUILD_GGML_CUDA_PLUGIN=ON -DGGML_CUDA_GRAPHS=ON \
  -DNVK_CUDA_GPU_ARCH="$TARGET" \
  -DGGML_SOURCE_DIR="$GGML_SOURCE_DIR" -DGGML_BASE_DYLIB="$GGML_BASE_DYLIB" \
  -DNVK_CUDA_SDK_BIN="$NVK_CUDA_SDK_BIN" \
  -DCOMPILE_CU_OBJECT="$PWD/cuda/kernels/compile-cu-object.sh"
cmake --build "$out/ggml" --target ggml-cuda --parallel 2
otool -L "$out/ggml/libggml-cuda.dylib"
```

Keep the build evidence for embedded target, Mach-O x86-64, host
registration, strict link, runtime dependencies and package relocation.
Stage the matching `llama-completion`, CUDA backend, SDK libraries, kernel
images and renderer together. See the
[allocation preflight and inference examples](tests/ggml-graph/README.md#running-a-model-with-the-packaged-renderer).
Set `LLAMA_BIN` to the staged `bin` directory and `MODEL` to a local
Qwen3-8B Q4_K_M GGUF for this example. Use Bash with the `run_log` function
from the first hardware test. `--verbose` exposes the model loader's
device and layer-offload messages in the pinned b12921 client.

```bash
DYLD_LIBRARY_PATH="$LLAMA_BIN" \
  run_log "$out/logs/llama-devices.log" "$LLAMA_BIN/llama-completion" --list-devices

for graphs in disabled default; do
  if [ "$graphs" = disabled ]; then
    export GGML_CUDA_DISABLE_GRAPHS=1
  else
    unset GGML_CUDA_DISABLE_GRAPHS
  fi
  DYLD_LIBRARY_PATH="$LLAMA_BIN" GGML_CUDA_PDL=0 \
    run_log "$out/logs/llama-$graphs.log" "$LLAMA_BIN/llama-completion" \
    --device CUDA0 -m "$MODEL" -ngl 37 -t 4 -c 256 -b 1 -ub 1 \
    --verbose --offline --temp 0 --no-conversation -n 20 \
    -p 'The capital of France is'
done
```

Check `CUDA0` points to the tested NVIDIA GPU. For Qwen3-8B the full-offload
target is 37/37 layers, including the output layer. The logged count for a
different model may differ. Record model and quantization, prompt, context,
batch, generated output, and exit code. Compare Graph-enabled and disabled
runs at the same settings. For claims about graph capture/replay, verify the
calls with the [graph trace](tests/ggml-graph/README.md#verifying-cuda-graph-replay).
If comparing performance, keep GPU layers, context and prompts fixed, then
record prompt and decode rates separately. Use a GPU VA range only when it
has been verified for the selected renderer.

## Diagnose the first failure

| First symptom | What to check |
| --- | --- |
| GPU missing or `cuInit`/context creation fails | Active kext, actual dylib path, NVK device selection and required Vulkan features. Establish a probe before changing CUDA libraries. |
| GPU detected without expected compute capability | Compare PCI vendor/device ID to `device_target.h`. Verify SDK build provenance. |
| `CUDA_ERROR_INVALID_IMAGE` or `CUDA_ERROR_NOT_SUPPORTED` | Read the preceding log. Verify physical SM, ELF ABI, container entry and target fallback. If `vkCreateCuModuleNVX` ran, also run the renderer A/B test. |
| `vkCreateCuModuleNVX` returns `-3` | Compare renderer hashes and keep the actual module bytes fixed. Inspect physical/virtual SM decoding, accepted cubin layout and compute state. |
| `cuModuleGetFunction` fails after module import | Confirm the exact entry and ELF symbol visibility. Compare against the build manifest and the expected mangled name. |
| JIT helper missing or PTX rejected | Verify the x86-64 nvJitLink cache and matching `ptxjit`. Record the first compiler diagnostic, `.version`, `.target` and selected native SM. |
| Import passes but launch, synchronization, or guards fail | Check parameter metadata and launch sizes, shared/local windows, device globals and numerical oracle. Keep the smallest failing dispatch. |
| GEMM fails after vector tests pass | Inspect the resolved classic GEMM, pointer-array and cuBLASLt images. Check target, dtype/layout, ABI and numerical results before running the model. |
| `CUDA0` missing, CPU fallback, or model allocation fails | Verify dylib dependencies, actual plugin and embedded SM, device selection and model VRAM. Compare the single-allocation limit with the renderer and ggml preflight. |
| Graph run diverges from the same non-Graph run | Compare outputs and first errors at fixed model settings. Trace capture, update and replay separately. |

## Report and package

Submit the highest stage that passed using the
[GPU compatibility issue template](https://github.com/GeekAudio/Hackintosh-cuda/issues/new?template=gpu-port.yml)
and the [evidence guide](GPU-EVIDENCE.md). Include one row per renderer and
image when results differ. Redact user paths and serials from the shared
logs. Keep raw logs locally.

| Stage | Evidence to retain |
| --- | --- |
| Device | PCI IDs, macOS build, kext and NVK revision, renderer path/hash, SDK commit, detected capability |
| Build and inspect | Source revision/hash, tools and target flags, native cubin SHA-256, ELF ABI, entry and parameter metadata |
| Import | Actual renderer, image hash, module load and entry lookup, exit status |
| Execute | File/memory/fatbin/Runtime results, vectors and guards, matrix reference checks, first failure |
| Infer | App and plugin build, model/quantization, exact arguments, CUDA device, offload, output, Graph comparison |

For a candidate ZIP, keep the app and SDK host binaries, matching device
images, test commands and renderer provenance together. Use relative
library links and verify the extracted tree, `VERSION`, `SHA256SUMS`,
dylib dependencies and signatures. Include the current installer only
when its target gate and activation checks cover that board. Test an
extracted candidate before system deployment. Re-run the smoke tests on
the target board and the regression suite on a previously qualified
board before adding the new board to an inference release. See the
[inference packager](inference/package.sh) and
[release workflow](README.md#build-an-inference-release).

## Example: RTX 4060 Ti (`sm_89`)

Use `TARGET=sm_89`, `VIRTUAL_TARGET=compute_89`, and `KERNEL_SM=89`.
The [Issue #1 evidence](GPU-EVIDENCE.md#recheck-issue-1-with-the-bundled-renderer)
has two distinct lessons. The 8 GB `10de:2803` board passed the native
vector test with both tested renderers. The later 95-image set imported
95/95 with the bundled renderer and 26/95 with system 3.0.5. Those counts
cover import only. Use the bundled renderer for the numerical and model
acceptance runs, and keep the system renderer as the explicit control.
[Community report](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230)

## Example: RTX 5060 (`sm_120`)

The RTX 5060 (`10de:2f06`) uses `sm_120`, `compute_120`, and `KERNEL_SM=120`.
Use the installed NVK renderer and verify matrix numerics and a full model
on the 8 GB board. [RTX 5060 kernel results](GPU-EVIDENCE.md#rtx-5060-blackwell-kernel-results)

## Example: RTX 5080 (`sm_120`)

Use `TARGET=sm_120`, `VIRTUAL_TARGET=compute_120`, and `KERNEL_SM=120`.
The SDK maps `10de:2c02` to capability 12.0. Use the renderer from the
working RTX 5080 driver first. The SDK can build the diagnostics and import
native ABI 8 images for this target. Verify the matrix paths on the board.
Build the b12921 backend with `-DNVK_CUDA_GPU_ARCH=sm_120`. In the combined
ZIP the launcher selects this backend only after the system NVK reports 12.0.

## 简体中文

本指南适用于 x86-64 macOS 上的本地大模型推理。移植涉及四部分：能初始化显卡的
macOS 驱动、NVK 渲染器、CUDA Driver/Runtime 和推理库，以及内嵌目标架构内核的
llama.cpp 后端。已验收的板卡、系统与工作负载见[兼容列表](INFERENCE-COMPATIBILITY.md)。

[移植路线](#选择移植路线) · [硬件与环境](#采集硬件与构建环境) · [获取镜像](#构建测试镜像) · [真机测试](#按顺序移植和验收) · [整模型推理](#验证-llamacpp-后端和整模型) · [故障定位](#按首个错误定位问题) · [提交与打包](#提交结果与打包)

### 选择移植路线

先核对 PCI 厂商/设备 ID、显存及可取得的子系统 ID，再查 NVIDIA 的计算能力表。
例如 8.9 的原生目标是 `sm_89`，PTX 虚拟目标是 `compute_89`。cubin 包含 GPU
执行的机器码，PTX 需要由编译器或 JIT 生成机器码，fatbin 可以容纳多个 cubin 或
PTX 镜像。记录完整编译参数，包括架构或家族后缀。
[NVIDIA 显卡计算能力](https://developer.nvidia.com/cuda/gpus) ·
[旧款显卡](https://developer.nvidia.com/cuda/gpus/legacy) ·
[NVCC 目标选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)

| 起点 | 先做什么 |
| --- | --- |
| 驱动无法初始化，或 NVK 建立不了计算上下文 | 核对驱动和 NVK。需要计算队列、buffer device address 和 `VK_NVX_binary_import`。[Vulkan 扩展说明](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NVX_binary_import.html) |
| 新 PCI ID 对应已有 SM | 确认 PCI 映射后，先在新板卡上测试现有目标的镜像。不同显存版本分别记录。 |
| 新的原生 SM，包括同一主版本内不同 SM | 优先编译精确匹配的 cubin。若想复用旧镜像，要验证 NVK 导入、SDK 的精确目标检查和真机数值结果。[NVIDIA 二进制兼容规则](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#binary-compatibility) |
| 目标有 `a`、`f` 等后缀 | 分别核对编译器、设备范围、ELF 字段和 SDK 选图逻辑。本文的数字 SM 变量对应无后缀目标。 |

### 采集硬件与构建环境

先在 Intel Mac 的仓库根目录用 Bash 执行[硬件采集命令](#collect-hardware-and-build-details)。
保存 macOS 构建号、`uname -m`、NVIDIA 板卡 ID 和显存、已加载驱动版本、NVK
版本和 SHA-256，以及 SDK 的 Git 提交。PCI 设备 ID 与 PCI 总线地址是两项信息，
报告时各自标明。对照测试用同一个驱动、SDK 和 cubin，只切换渲染器。

安装 Xcode Command Line Tools，准备 Khronos Vulkan-Headers，将
`VULKAN_HEADERS` 指向其 `include` 目录。按上方的板卡表设置 `TARGET` 和
`VIRTUAL_TARGET`，执行同一节的 `make` 命令生成探针。后续命令使用同一个 Bash
会话中的 `out`、`CUBIN` 和 `FATBIN`。每种架构使用独立输出目录。

`KERNEL_SM` 指定 cuBLAS/cuBLASLt 查找的内核文件名，以及 Driver 初始化前 Runtime
注册所用的目标。Driver 初始化后按识别到的 PCI 设备选择镜像和 JIT 目标。当前
Makefile 接受 86、89、120。通用 `make test` 含多项 `sm_86` 预编译测试，新卡先用
指南里的独立诊断命令。

### 构建测试镜像

按来源选择[对应命令](#build-a-test-image)。

1. **已有 cubin 或 Base64。** 使用 `cuda/extract-cubin.py`，也可使用 Release 中的
   `tools/extract-cubin.py`。按 `--sm`、`--entry` 和 SHA-256 筛选，复制到
   `$CUBIN`。fatbin、dylib 或程序中的内嵌镜像应使用能解析容器的工具，例如
   CUDA 构建机上的 `cuobjdump`。参数布局不清楚的第三方内核只做导入检查。
2. **从 `.cu` 重编。** 在安装了支持目标架构的 NVCC 的机器上，用原生目标输出
   cubin，用虚拟目标输出 PTX。编译可在没有 GPU 的构建机上完成。记录工具链版本、
   目标参数、源码提交、入口和 SHA-256，再将镜像复制到待测机器。
3. **在 Intel Mac 链接已有 PTX。** 运行 `cuda/kernels/cache-nvjitlink.sh`，
   它会校验 NVIDIA 12.9.86 wheel 和链接库。用当前 SDK 的
   `ptxjit --arch="$TARGET"` 链接，并重新核对输出的物理 SM。如果版本或指令
   无法编译，回到原始 `.cu`。复测社区重定向镜像时，保留变更前后的 PTX 和哈希。
4. **在 Intel Mac 用 NVRTC。** 按[本地 NVRTC 命令](#compile-locally-with-nvrtc)
   设置开发 SDK 路径并创建编译客户端。传 `$TARGET` 输出 cubin，传
   `$VIRTUAL_TARGET` 输出 PTX。客户端会检查数字架构是否受支持并打印编译日志。
   编译经典 GEMM 时，用同一客户端传入 CUDA 12.9 头文件目录。
   [NVRTC API](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html)

ELF ABI 7 的物理 SM 在 `e_flags` 低字节，ABI 8 在第 8–15 位。虚拟 SM 是独立字段。
重命名文件或修改头部不会改变机器码。对每个镜像记录 ELF ABI、物理 SM、入口、大小
和 SHA-256。入口名一致只确认符号存在，参数和数值还要继续验证。

### 按顺序移植和验收

#### 首次真机测试

按[真机探针命令](#first-hardware-test)显式指定 `CUDA_VK_ICD_LIBRARY`，用
`--probe` 核对测试实际选中的 NVIDIA 显卡。退出码为 0 且没有
`Compute capability` 时，只能确认探针已初始化，计算能力映射仍需检查。

接着用 `--import-only 镜像 入口名` 检查 `cuModuleLoad` 和
`cuModuleGetFunction`，再用项目的 `vector_add` 分别从文件和内存执行。两种
执行都应对 1、64、65、4099 元素通过 CPU 参考值和边界保护检查，退出码为 0。

#### 渲染器 A/B 对照

执行[对照命令](#compare-system-and-candidate-nvk)，分别将环境变量指向系统 NVK
与候选 NVK 的绝对路径。系统路径通常为
`/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`。用
`DYLD_PRINT_LIBRARIES=1` 核对实际加载文件，记录两份 SHA-256。显式指定路径可以
避免解压 SDK 默认选中相邻渲染器。两组使用相同 cubin、入口、SDK 和驱动。
这种对照只为当前测试进程选库。

#### fatbin、PTX JIT 与 Runtime

按 [fatbin 和 JIT 命令](#verify-fatbin-ptx-jit-and-runtime)准备 NVIDIA x86-64
nvFatbin 与 nvJitLink，先构造只含目标 cubin 的 fatbin。分别验证 Driver 的文件和
内存加载、Runtime 提前注册以及 PTX JIT。多镜像容器还要验证优先选中精确的原生
镜像、合适的 PTX 回退，以及无兼容镜像时的错误。核查容器里的 ELF 目标和外层标记。

用目标 SM 重编 [设备全局变量](tests/device_globals/README.zh-CN.md)和共享/局部地址
测试，再运行同一节的 `generic_address_spaces`。导入通过后，内核仍可能需要
该架构的计算队列和地址窗口配置。RTX 3080 的 SM86 窗口是参考，应在目标 GPU 上
实测。[NVK 补丁](renderer/nvk-module-globals.patch)

### 为新目标修改 SDK

| 要改的位置 | 核对什么 |
| --- | --- |
| [`device_target.h`](device_target.h)、[`device_info.c`](device_info.c) | 添加已确认的厂商/设备 ID。核对 Driver 和 Runtime 的计算能力、显存和工作组限制。原有探针可能对未映射设备回退到 SM86，不能据此确认新卡已适配。 |
| [ELF 检查](cubin_elf.h)、[入口枚举](cubin_entries.c)、[模块加载](cuda_subset.c) | 核查 ABI 7/8 的物理目标读取、入口、参数布局、设备符号和不匹配镜像的拒绝行为。 |
| [fatbin 解析](fatbin_image.c)、[模块入口](module_image.c)、[PTX 加载](ptx_loader.c)、[Driver 链接](driver_link.c)、[`ptxjit`](kernels/ptxjit.c) | 使用同一目标选择容器和调用 nvJitLink，验证输出 ELF。分别检查 Driver 初始化后的加载和 Runtime 提前注册。 |
| [cuBLAS](cublas_api.c)、[cuBLASLt](cublaslt_matmul.c)、[Makefile](Makefile) | 重编应用实际使用的库内核。核查打包后的文件名、默认查找路径和相对链接。 |
| [CUDA 对象编译](kernels/compile-cu-object.sh)、[后端构建](tests/ggml-graph/build-backend.cmake) | 核查 LLVM/PTX 版本、Mach-O 内嵌镜像、主机注册和应用专用的多镜像规则。 |

新增数字 SM 时，同步更新 `Makefile` 允许值、`cubin_elf.h` 的
`nvk_cuda_supports_native_sm` 和 `ptxjit --arch` 参数解析。补上 PCI 映射测试，
并验证错误架构的 cubin 在调用 NVK 前就被拒绝。发布打包前，分别复测新目标的
fatbin 精确匹配和 PTX 回退。

### 推理库数值验证

运行 [GEMM 构建与验证命令](#verify-inference-libraries)。先从
`kernels/macuda/tinyblas_gemm_f32.cu` 编译经典 cuBLAS GEMM，用 NVCC 或配置好
CUDA 头文件的 NVRTC 生成 `macuda/gemm.$TARGET.cubin`。指针数组批量 GEMM 和
cuBLASLt 各有独立的 cubin。用命令里的环境变量指明镜像，验证三类测试均使用当前
架构。打包后再清除覆盖变量，复测默认查找。

记录数据类型、布局、转置、批量形状、CPU 参考值误差和保护区。检查目标应用使用的
流、事件和 CUDA Graph。只有工作负载用到 cuDNN、cuFFT 等库时，才把对应算子纳入
这轮推理验收。库镜像的导入统计与库内核数值结果分别记录。

### 验证 llama.cpp 后端和整模型

cuBLAS 镜像和 `libggml-cuda.dylib` 的内嵌 CUDA 镜像是两套输入。按照
[后端构建命令](#verify-the-llamacpp-backend-and-model)与
[中文工具链说明](tests/ggml-graph/README.zh-CN.md#构建上游后端)准备固定版
llama.cpp 源码、匹配的主机库及 LLVM/CUDA 12.9 工具链。配置
`-DNVK_CUDA_GPU_ARCH="$TARGET"`，使用同一架构构建的 SDK。b12921 现有脚本支持
`sm_86`、`sm_89` 和 `sm_120`。普通 `sm_120` 后端使用上游通用 FP4 路径。新增目标
需要扩展编译器与应用后端，再检查每个 Mach-O
对象的镜像、符号和严格链接结果。

在目标机上先用 `--list-devices` 核对 `CUDA0`，再运行同节的 GGUF 命令。以
Qwen3-8B Q4_K_M 为例，`--verbose` 会打印模型加载和卸载记录。完整卸载目标是
37/37 层，包含输出层。其它模型以其
实际层数为准。固定提示、上下文、批量和生成参数，对比 CUDA Graph 开关两组
输出、退出状态与首个错误。如需证明 Graph 捕获和重放，请按
[Graph 跟踪说明](tests/ggml-graph/README.zh-CN.md)记录调用。测性能时固定卸载层数，
分别记录提示处理和生成速度。仅在匹配的 NVK 渲染器上使用已经验证的 GPU VA 范围。

### 按首个错误定位问题

| 首个现象 | 排查顺序 |
| --- | --- |
| GPU 找不到，或 `cuInit`/上下文创建失败 | 已加载驱动 → 实际 NVK 路径 → 设备选择和 Vulkan 计算特性。 |
| 有 GPU，无计算能力或能力值不符 | PCI 厂商/设备 ID → `device_target.h` → 实际编译的 SDK。 |
| `CUDA_ERROR_INVALID_IMAGE` 或 `CUDA_ERROR_NOT_SUPPORTED` | 先看底层日志。核对物理 SM、ELF ABI、fatbin 标记和 PTX 回退；若已到 Vulkan 导入，再做 NVK 对照。 |
| `vkCreateCuModuleNVX` 返回 `-3` | 同一镜像、入口和驱动，切换渲染器；核对 NVK 读取的物理与虚拟 SM、镜像布局和计算状态。 |
| 模块能加载，`cuModuleGetFunction` 失败 | 对照真实入口名、ELF 符号可见性和编译清单。 |
| PTX JIT 失败 | 查 x86-64 nvJitLink、匹配的 `ptxjit`、PTX 版本和目标，保留第一条编译器报错。 |
| 导入通过，运行或边界检查失败 | 缩小到单一内核，查参数布局、工作组、共享/局部窗口和设备全局变量。 |
| 向量通过，矩阵失败 | 查实际选中的经典 GEMM、批量 GEMM 和 cuBLASLt 镜像，再核对 ABI、数据类型和布局。 |
| 模型回退 CPU、初始化或分配失败 | 先查 `CUDA0`、实际插件和内嵌 SM，再查动态库依赖、显存和 NVK 最大单次分配。 |
| Graph 模式与关闭 Graph 的运行结果不同 | 保持命令其它参数一致，比较输出和首个错误。分别检查 capture、update 和 replay。 |

### 提交结果与打包

按[兼容 Issue 模板](https://github.com/GeekAudio/Hackintosh-cuda/issues/new?template=gpu-port.yml)
提交硬件信息、最高通过阶段和首个失败命令。参考[证据采集指南](GPU-EVIDENCE.md#简体中文)。
两份渲染器或两份 cubin 的结果分别记录。公开前去掉用户目录、设备序列号和凭据。

| 通过阶段 | 建议附上的证据 |
| --- | --- |
| 识别 | PCI ID、显存、macOS、驱动和 NVK 版本、渲染器哈希、SDK 提交、探针输出。 |
| 编译与检查 | 源码和工具链版本、编译参数、ELF ABI、物理 SM、入口及 SHA-256。 |
| 导入 | 镜像哈希、实际选择的渲染器、模块和入口的结果与退出码。 |
| 数值执行 | 文件、内存、fatbin 与 Runtime 结果，向量保护值、矩阵参考值和首个失败。 |
| 整模型推理 | 应用及插件版本、模型和量化、完整命令、GPU 卸载层数、输出与 Graph 开关结果。 |

测试 ZIP 应配套装入主机程序、SDK 库、目标 cubin、renderer 来源和复测命令。核对
解压后的 `VERSION`、`SHA256SUMS`、相对动态库链接、签名和实际加载记录。正式
安装包需要有适用该板卡的安装检查和激活验证。先从独立目录完成目标显卡的整模型
复测，再在已有支持显卡做回归，最后才将板卡列入推理发布支持范围。当前
[打包脚本](inference/package.sh)接受已验收的 RTX 3080 SDK，并可加入 `sm_120` 配置。

### 示例：RTX 4060 Ti 怎么获取 `sm_89`

设置 `TARGET=sm_89`、`VIRTUAL_TARGET=compute_89`、`KERNEL_SM=89`。
已证实的真机记录来自 8 GB、`10de:2803` 板卡。系统和包内 NVK 都通过了原生
向量测试。随后社区 95 个镜像在包内渲染器导入 95/95，在系统 3.0.5 导入 26/95。
这组计数只覆盖导入。矩阵、地址空间和整模型优先用包内渲染器按上文验收。
[Issue #1 对照记录](GPU-EVIDENCE.md#使用包内渲染器复测-issue-1) ·
[社区镜像实测](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230)

### 示例：RTX 5060（`sm_120`）

RTX 5060（`10de:2f06`）使用 `sm_120`、`compute_120` 和 `KERNEL_SM=120`。
使用系统 NVK，在 8 GB 板卡上验证矩阵数值和整模型推理。
[RTX 5060 内核实测](GPU-EVIDENCE.md#rtx-5060-blackwell-内核实测)

### 示例：RTX 5080（`sm_120`）

设置 `TARGET=sm_120`、`VIRTUAL_TARGET=compute_120`、`KERNEL_SM=120`。
`10de:2c02` 应报告 12.0。使用 RTX 5080 已验证可工作的驱动及其 NVK，先做
原生 ELF ABI 8、向量和矩阵检查。b12921 通过 `-DNVK_CUDA_GPU_ARCH=sm_120`
构建原生后端。整合 ZIP 在系统 NVK 报告计算能力 12.0 后自动选择这套后端。
