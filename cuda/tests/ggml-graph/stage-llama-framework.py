#!/usr/bin/env python3
"""Stage and validate llama.cpp beside a versioned NVK CUDA SDK."""

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile


GRAPHS = (("scale", (), "SCALE -> SCALE"),
          ("softmax", ("--scale-softmax",), "SCALE -> SOFT_MAX"),
          ("rms_scale_mul", ("--rms-scale-weight",), "RMS_NORM -> MUL"))
LLAMA_COMMIT_FULL = "08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d"
LLAMA_COMMITS = {LLAMA_COMMIT_FULL, LLAMA_COMMIT_FULL[:8]}
LLAMA_BUILD_NUMBER = "12921"
STRIP_NAMES = {"CUDA_VK_ICD_LIBRARY", "VK_ICD_FILENAMES", "VK_DRIVER_FILES",
               "VK_ADD_DRIVER_FILES", "VK_LAYER_PATH", "VK_INSTANCE_LAYERS"}


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(args, cwd="/", env=None):
    try:
        return subprocess.run(args, cwd=cwd, env=env, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("{} failed:\n{}".format(" ".join(map(str, args)),
                                                    ((exc.stdout or "") + (exc.stderr or "")).strip()))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def version(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines()
                if "=" in line and not line.lstrip().startswith("#"))


def cache(path, key, default=None):
    prefix = key + ":"
    for line in path.read_text().splitlines():
        if line.startswith(prefix) and "=" in line:
            return line.split("=", 1)[1]
    if default is not None:
        return default
    raise RuntimeError("{} is missing {}".format(path.name, key))


def verify_sums(root, required):
    sums = root / "SHA256SUMS"
    need(sums.is_file(), "{} is missing SHA256SUMS".format(root.name))
    names = set()
    for number, line in enumerate(sums.read_text(encoding="ascii").splitlines(), 1):
        match = re.fullmatch(r"[0-9a-fA-F]{64}  (.+)", line)
        need(bool(match), "invalid SHA256SUMS line {}".format(number))
        name = PurePosixPath(match.group(1))
        need(not name.is_absolute() and ".." not in name.parts, "unsafe SHA256SUMS path")
        names.add(str(name))
    need(required <= names, "SHA256SUMS misses: {}".format(", ".join(sorted(required - names))))
    run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=str(root))


def sdk_info(sdk):
    vp = sdk / "VERSION"
    need(vp.is_file() and (sdk / "LICENSE").is_file(), "--sdk needs VERSION and LICENSE")
    v = version(vp)
    need(v.get("architecture") == "x86_64" and "sm_86" in v.get("target_gpu", "")
         and v.get("sdk_inputs") == "clean", "--sdk VERSION is not a clean x86_64 sm_86 SDK")
    verify_sums(sdk, {"VERSION", "LICENSE", "bin/libcuda_nvk.dylib",
                      "bin/libcudart_nvk.dylib", "bin/libcublas_nvk.dylib",
                      "bin/libcublasLt_nvk.dylib", "renderer/libvulkan_nouveau.dylib"})
    for name in ("libcuda.dylib", "libcudart.dylib", "libcublas.dylib", "libcublasLt.dylib"):
        need((sdk / "bin" / name).exists(), "SDK compatibility link is missing: " + name)
    return v


def build_info(tools, backend, source):
    need((source / "LICENSE").is_file() and
         (source / "ggml/src/ggml-cuda/CMakeLists.txt").is_file(), "--upstream is not llama.cpp")
    tc, bc = tools.parent / "CMakeCache.txt", backend / "CMakeCache.txt"
    need(tc.is_file() and bc.is_file(), "build inputs must be CMake build directories")
    need(Path(cache(tc, "CMAKE_HOME_DIRECTORY")).resolve() == source,
         "--tools-bin was built from a different --upstream tree")
    need(Path(cache(bc, "GGML_SOURCE_DIR")).resolve() == (source / "ggml").resolve(),
         "--backend-build was built from a different ggml source tree")
    need(cache(bc, "BUILD_GGML_CUDA_PLUGIN") == "ON", "CUDA plugin is not enabled in --backend-build")
    files = (tools / "llama-bench", tools / "llama-completion", backend / "libggml-cuda.dylib",
             backend / "ggml_graph_client", backend / "ggml_q4k_preflight",
             backend / "ggml_cuda_max_allocation_preflight")
    for f in files:
        need(f.is_file() and os.access(f, os.X_OK), "missing executable/build output: " + f.name)
    info = tools.parent / "common/build-info.cpp"
    need(info.is_file(), "llama CMake build-info.cpp is missing")
    text = info.read_text()
    commit = re.search(r'LLAMA_COMMIT\s*=\s*"([^"]+)"', text)
    number = re.search(r"LLAMA_BUILD_NUMBER\s*=\s*(\d+)", text)
    need(commit and number, "llama CMake build-info.cpp has no commit/build number")
    need(commit.group(1).lower() in LLAMA_COMMITS and number.group(1) == LLAMA_BUILD_NUMBER,
         "tools build identity must be b12921 / {} (got {} / {})".format(
             LLAMA_COMMIT_FULL[:8], commit.group(1), number.group(1)))
    graphs = cache(bc, "GGML_CUDA_GRAPHS", default="OFF").upper() in ("ON", "TRUE", "YES", "Y", "1")
    imports = {line.split()[-1] for line in run(["nm", "-u", backend / "libggml-cuda.dylib"]).stdout.splitlines()
               if line.strip()}
    graph_imports = {"_cudaStreamBeginCapture", "_cudaStreamEndCapture", "_cudaGraphLaunch"}
    need(graph_imports.issubset(imports) if graphs else not graph_imports.intersection(imports),
         "CUDA Graph imports do not match the backend build configuration")
    return digest(backend / "libggml-cuda.dylib"), commit.group(1), number.group(1), graphs


def clean_env(pdl=False):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("DYLD_", "NVK_", "GGML_")) and k not in STRIP_NAMES}
    if pdl:
        env["GGML_CUDA_PDL"] = "0"
    return env


def pass_result(stdout, marker, label):
    found = [line.strip() for line in stdout.splitlines()
             if line.startswith("PASS ") and marker in line]
    need(len(found) == 1, label + " did not produce one PASS result")
    return found[0]


def check_tool_version(executable, name, commit, build_number, env):
    result = run([executable, "--version"], env=env)
    match = re.search(r"\bbuild\s+(\d+),\s+commit\s+([0-9a-fA-F]+)",
                      result.stdout + result.stderr)
    need(match is not None, name + " --version did not report a build identity")
    actual_number, actual_commit = match.group(1), match.group(2).lower()
    need(actual_number == build_number and actual_commit == commit.lower(),
         "relocated {} reports unexpected build identity: {} / {}".format(
             name, actual_number, actual_commit))
    return "build {}, commit {}".format(actual_number, actual_commit)


def validate(stage, sdk, disable_pdl, commit, build_number):
    b, plugin, env = stage / "bin", stage / "bin/libggml-cuda.dylib", clean_env()
    results = []
    for name in ("llama-bench", "llama-completion"):
        identity = check_tool_version(b / name, name, commit, build_number, env)
        results.append((name + "_version", identity))
    capacity = run([b / "ggml_cuda_max_allocation_preflight", plugin,
                    sdk / "bin/libcuda_nvk.dylib"], env=env)
    results.append(("max_allocation", pass_result(capacity.stdout, "ggml CUDA allocation limit",
                                                  "allocation limit")))
    for name, flags, marker in GRAPHS:
        out = run([b / "ggml_graph_client", *flags, plugin], env=env).stdout
        results.append(("graph_" + name, pass_result(out, marker, marker)))
    q4env = clean_env(disable_pdl)
    for width in ("256", "512"):
        out = run([b / "ggml_q4k_preflight", plugin, width, "384"], env=q4env).stdout
        lines = [x.strip() for x in out.splitlines()
                 if x.startswith("PASS upstream ggml Q4_K one-token matmul:")]
        for pattern in ("balanced", "varied"):
            found = [x for x in lines if "q8_groups=" + pattern in x]
            need(len(found) == 1, "Q4_K {} did not pass {} mode".format(width, pattern))
            results.append(("q4k_{}_{}".format(width, pattern), found[0]))
        need(len(lines) == 2, "Q4_K {} must report balanced and varied PASS results".format(width))
    # No plugin-path variable: llama.cpp searches beside llama-bench for libggml-cuda.so.
    out = run([b / "llama-bench", "--list-devices"], env=env)
    device = next((x.strip() for x in (out.stdout + out.stderr).splitlines()
                   if "CUDA0:" in x and "RTX 3080" in x), None)
    need(device, "bare llama-bench did not discover CUDA0 on the RTX 3080")
    results.append(("llama_device_discovery", device))
    return results


def macho_files(directory):
    magic = {b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
             b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
    result = []
    for f in directory.iterdir():
        if f.is_file() and not f.is_symlink():
            with f.open("rb") as stream:
                if stream.read(4) in magic:
                    result.append(f)
    need(result, "staged bin has no Mach-O files")
    return result


def relocate_sign(files, plugin, sdkname):
    for f in files:
        info = run(["otool", "-l", f]).stdout
        old = re.findall(r"cmd LC_RPATH\s+cmdsize \d+\s+path (.*?) \(offset \d+\)", info)
        cmd = ["install_name_tool"]
        for path in dict.fromkeys(old):
            cmd.extend(("-delete_rpath", path))
        cmd.extend(("-add_rpath", "@loader_path"))
        if f == plugin:
            cmd.extend(("-add_rpath", "@loader_path/../../{}/bin".format(sdkname)))
        run(cmd + [f])
        run(["lipo", f, "-verify_arch", "x86_64"])
        run(["codesign", "--force", "--sign", "-", f])
        run(["codesign", "--verify", "--strict", f])


def write_manifest(stage, sdk, sdkv, plugin_sha, tools_commit, build_number, results, disable_pdl, graphs):
    fields = ["sdk_root=" + sdk.name,
              "sdk_source_commit=" + sdkv.get("source_commit", "unknown"),
              "llama_tools_commit=" + tools_commit, "backend_build_sha256=" + plugin_sha,
              "llama_build_number=" + build_number,
              "cuda_graphs=" + ("enabled" if graphs else "disabled"),
              "q4_pdl=" + ("0 (Q4_K checks only)" if disable_pdl else "default"),
              "plugin_alias=bin/libggml-cuda.so -> libggml-cuda.dylib"]
    fields.extend("{}={}".format(k, v) for k, v in results)
    (stage / "VERSION").write_text("\n".join(fields) + "\n")
    sums = []
    for f in sorted(stage.rglob("*")):
        if f.is_file() and not f.is_symlink() and f.name != "SHA256SUMS":
            sums.append("{}  {}\n".format(digest(f), f.relative_to(stage).as_posix()))
    (stage / "SHA256SUMS").write_text("".join(sums), encoding="ascii")
    verify_sums(stage, {"VERSION", "LICENSE.llama.cpp", "bin/llama-bench", "bin/llama-completion",
                        "bin/libggml-cuda.dylib", "bin/ggml_graph_client", "bin/ggml_q4k_preflight",
                        "bin/ggml_cuda_max_allocation_preflight"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tools-bin", required=True)
    p.add_argument("--backend-build", required=True)
    p.add_argument("--sdk", required=True, help="versioned SDK root, not current/latest")
    p.add_argument("--upstream", required=True)
    p.add_argument("--output", required=True, help="existing parent directory for SDK and stage")
    p.add_argument("--q4-disable-pdl", action="store_true",
                   help="set GGML_CUDA_PDL=0 only for Q4_K checks; record in VERSION")
    a = p.parse_args()
    try:
        tools, backend, source, output = [Path(x).expanduser().resolve(strict=True) for x in
                                          (a.tools_bin, a.backend_build, a.upstream, a.output)]
        raw_sdk = Path(a.sdk).expanduser()
        need(raw_sdk.name not in ("current", "latest") and not raw_sdk.is_symlink(),
             "--sdk must name a versioned SDK root, not an alias")
        sdk = raw_sdk.resolve(strict=True)
        need(sdk.name == raw_sdk.name and sdk.parent == output,
             "--sdk must be a versioned sibling under --output")
        sdkv = sdk_info(sdk)
        plugin_sha, tools_commit, build_number, graphs = build_info(tools, backend, source)
        final = output / ("llama-cuda-b12921-" + sdk.name)
        need(not final.exists() and not final.is_symlink(), "refusing to overwrite " + final.name)

        with tempfile.TemporaryDirectory(prefix=".llama-stage-", dir=str(output)) as tmp:
            tmp = Path(tmp)
            stage, b = tmp / final.name, tmp / final.name / "bin"
            shutil.copytree(str(tools), str(b), symlinks=True)
            for name in ("libggml-cuda.dylib", "ggml_graph_client", "ggml_q4k_preflight",
                         "ggml_cuda_max_allocation_preflight"):
                shutil.copy2(str(backend / name), str(b / name))
            shutil.copy2(str(source / "LICENSE"), str(stage / "LICENSE.llama.cpp"))
            alias = b / "libggml-cuda.so"
            need(not alias.exists() and not alias.is_symlink(), "tools-bin already has libggml-cuda.so")
            alias.symlink_to("libggml-cuda.dylib")
            (tmp / sdk.name).symlink_to(str(sdk), target_is_directory=True)
            plugin = b / "libggml-cuda.dylib"
            relocate_sign(macho_files(b), plugin, sdk.name)
            for f in stage.rglob("*"):
                if f.is_symlink():
                    need(not os.path.isabs(os.readlink(f)), "stage contains an absolute symlink")
                    try:
                        f.resolve(strict=True).relative_to(stage)
                    except (OSError, ValueError):
                        need(False, "stage symlink is broken or escapes its root")
            results = validate(stage, sdk, a.q4_disable_pdl, tools_commit, build_number)
            write_manifest(stage, sdk, sdkv, plugin_sha, tools_commit, build_number,
                           results, a.q4_disable_pdl, graphs)
            need(not final.exists() and not final.is_symlink(), "refusing to overwrite " + final.name)
            stage.rename(final)

        print(final)
        for name, value in results:
            print("{}: {}".format(name, value))
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
