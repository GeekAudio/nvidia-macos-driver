import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import stage_package as stage
from package_geekaudio_r12 import ARCHIVE, clean, contents, git, record
from package_geekaudio_r13 import KERNEL, RELEASE, install_component

BASE = "28037681da3f59ad98d42c9d94cee1f295d70c6c"
SOURCE = "bc5453c22b69131b85e434472bf78f043af6ca72"
DONOR = "02b3ae4048d15a7f53fed190fce948b575a77bedc6f304475a0a571bb246b030"
TAG = "v3.4.1-geekaudio.13-prezero-r4.1"
FIXED = "89d3a1254d1ad858a22d35ca15fad8551fc0693b44467f21ed93c7002859674e"
SIGNED = "2aa3d3b4c7bdcb3b14717876ebf00f022794fda570c4bd29688b2d0c6b5b4dc6"
FLAGS = "-DNVRM_COPY_GPU_DEFAULT=1 -DNVRMFB_VBL_REQUESTS=3 -DNVRMFB_PREZERO_DISPLAY_RESERVE=2"


def bundle(root, builds, external):
    stage.validate_links(root)
    stage.verify_manifest(root)
    before = contents(root)
    identity = Path("PACKAGE-IDENTITY.json")
    meta = json.loads((root / identity).read_bytes())
    hashes = meta["components_sha256"]
    stage.require(meta["source_commit"] == BASE and meta["release_tag"] == RELEASE, "expected r13 stable")
    stage.require(all(before[Path(k)] == v for k, v in hashes.items()), "original component mismatch")
    fb, original = KERNEL["fb"]
    install_component(root, builds / "control" / fb.name, fb, original)
    stage.require(before == contents(root), "control failed to reproduce the released payload")
    binary = install_component(root, builds / "fixed" / fb.name, fb, FIXED)
    stage.require(stage.digest(root / binary) == SIGNED, "unexpected signed framebuffer")
    hashes[str(binary)] = SIGNED
    meta.update(source_commit=git("rev-parse", "HEAD"), base_source_commit=BASE, previous_source_commit=BASE,
                previous_archive_sha256=DONOR, release_tag=TAG, source_dirty=False)
    record(external, dict(source_commit=meta["source_commit"], release=TAG, kernel_source=SOURCE,
                          base=BASE, archive_sha256=DONOR, prior_manifest=before[Path("SHA256SUMS")],
                          control=before[binary], components=hashes, highdelay="f0ae3c692a533f4812f0de17064794f46ef5528b",
                          flags=FLAGS + " -DNVRMFB_PREZERO_R4_LIMITS=1", framebuffer_unsigned_sha256=FIXED))
    meta["detailed_build_record_sha256"] = stage.digest(external)
    record(root / identity, meta)
    stage.write_manifest(root)
    after = contents(root)
    stage.require(before.keys() == after.keys(), "file list changed")
    delta = {p for p in before if before[p] != after[p]}
    stage.require(delta == {binary, identity, Path("SHA256SUMS")}, "unexpected delta")
    stage.require(all(after[Path(k)] == v for k, v in hashes.items()), "component manifest mismatch")
    for directory in (stage.WINE, stage.ACCEL["15"].parent, stage.ACCEL["26"].parent):
        stage.verify_manifest(root / directory)
    stage.validate_modeset_abi(root)
    stage.validate_links(root)
    stage.validate_native_gld(root)
    stage.validate_video_runtime(root, inherited=True)
    print("Verified", len(after), "entries. Changed", *sorted(map(str, delta)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("r13", type=Path)
    parser.add_argument("builds", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage.require(not git("status", "--porcelain"), "clean source required")
    git("merge-base", "--is-ancestor", BASE, SOURCE)
    git("merge-base", "--is-ancestor", SOURCE, "HEAD")
    stage.require(not git("diff", "--name-only", SOURCE, "HEAD", "--", "kexts"), "kernel sources changed")
    stage.require(not git("diff", "--name-only", BASE, "HEAD", "--", "nvk", "video", "translator", "plugin", "package"),
                  "runtime inputs changed")
    stage.regular(args.r13)
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        work = Path(temp)
        archive = work / "r13.tar.gz"
        shutil.copyfile(args.r13, archive)
        stage.require(stage.digest(archive) == DONOR, "expected the published r13 driver archive")
        subprocess.run(["/usr/bin/tar", "-xpf", archive, "-C", work], check=True)
        bundle(work / "pkgroot", args.builds, work / "BUILD.json")
        with (work / ARCHIVE).open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as stream:
                stream.add(work / "pkgroot", arcname="pkgroot", filter=clean)
        for name in ("BUILD.json", ARCHIVE):
            (work / name).rename(args.output / name)
    print(stage.digest(args.output / ARCHIVE), ARCHIVE)


if __name__ == "__main__":
    main()
