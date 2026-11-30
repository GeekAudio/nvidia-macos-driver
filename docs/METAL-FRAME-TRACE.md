# Trace a Metal video frame to a display head

Use a short capture from one boot with the instrumented Metal plugin, NVAccel and NVRMFB. Each JSON output row identifies a primary-surface flip on one physical head. A mirrored output can produce a second row for the same source frame. Each source carries a media timestamp (`pts / scale`, in seconds, within `epoch`). Event `t` values use `mach_absolute_time()` ticks on the capture machine. Use `mach_timebase_info` to convert differences between those ticks to elapsed time.

## Capture on a test system

Tracing defaults to off. For a later hardware capture, set `NVMTL_FRAME_TRACE=1` in the user settings block of `/Library/GPUBundles/nvmtl/nvrm610.conf` before the compositor and player initialize the plugin. A single test process can instead keep its own setting with `NVMTL_PROCESS_ENV=1`. Enable the kernel records for the capture with `sudo sysctl -w debug.nvaccel_nmframe_trace=1`. Change this sysctl while WindowServer has no pending GPU surface marks. A busy transition returns `EBUSY`. An evicted or timed-out surface remains ineligible until it sends READY. If the overflow table also fills, writer attribution stays unavailable for the rest of that boot. Each kernel trace interval reserves at most 4,096 request cookies, so start the capture just before the segment of interest. Both the rendering process and the compositor must trace to follow an intermediate surface between them.

Capture unified log messages before starting playback, including the info level for the VT source hook.

```sh
log stream --style compact --level info --predicate 'eventMessage CONTAINS "NMFRAME "' > frames.log
```

Build the controlled probe on the test machine and use the path to a movie. The probe draws in a visible window. It prefers a display-capable NVIDIA Metal device, and its start record names the selected device.

```sh
xcrun --sdk macosx clang -fobjc-arc -fmodules -arch x86_64 -mmacosx-version-min=10.15 \
    -Wno-deprecated-declarations tools/video/metal_frame_probe.m -o /tmp/metal-frame-probe \
    -framework AppKit -framework AVFoundation -framework CoreVideo -framework CoreMedia \
    -framework IOSurface -framework Metal -framework QuartzCore -framework IOKit
NVMTL_PROCESS_ENV=1 NVMTL_FRAME_TRACE=1 /tmp/metal-frame-probe /path/to/movie.mov --frames 120
```

Stop the capture after a short playback segment, disable the kernel trace with `sudo sysctl -w debug.nvaccel_nmframe_trace=0`, and remove the plugin setting before the next launch. An incomplete capture can still identify which stage supplied evidence.

```sh
python3 tools/metal_frame_trace.py frames.log > frames.jsonl
python3 tools/metal_frame_trace.py --source probe frames.log > probe-frames.jsonl
```

The instrumented NVEncVT decoder reads `NVMTL_FRAME_TRACE` from its process environment at session creation. It emits `source origin=vt` for its output sample and IOSurface when its trace setting is enabled. The controlled playback probe emits `origin=probe` for the actual AVAssetReader pixel buffer it displays. This supplies sample timestamps on systems using a decoder without the VT hook. Select one source when both producers describe a surface in the same capture. Other players or decoders need to expose a PTS and surface at their own output boundary for a matching source record.

## Read a frame

- `source` records the source session, frame ID, PTS, IOSurface ID and seed. An invalid PTS has scale zero and cannot establish a media frame.
- `edge` records a source IOSurface, plane and seed bound to a draw or copy which targets another surface. `write` identifies the contributing operation and output plane. A published intermediate version (`pub=1`) can connect an app and a compositor across processes. The analyzer requires the producer's GPU completion and publication to precede the recorded consumer. Multiple draws can contribute to one published surface.
- `gpu_done` names a process, plugin session, command buffer and part. A successful GPU completion on the relevant part links a rendered attachment to its writer. `mark` records the kernel writer token for that surface. The token tracks writes reported by the WindowServer plugin. An external producer writing outside the instrumented path supplies no evidence about its pixels. This token ties the compositor's command buffer to the display transaction even if the surface seed subsequently changes.
- `swap` and `latch` must match on head, flip cookie, surface and writer. A positive `writer_check` for a direct flip must establish the same writer through the latch observation. A buffered copy instead uses a `copy` record with `route=buffered`, followed by `copy_check` and the matching physical-head `swap`/`latch`. Its `copy` timestamp is after pixels have reached the private KMS back buffer; the back buffer's surface identity must match the submitted flip. `copy_check` rechecks the source IOSurface writer after the copy call returns. It may appear before or after the flip records in time, but must be at or after copy completion; the copy must precede swap, and swap must precede latch. A missing confirmation, changed source writer, replaced queued frame, or absent/mismatched flip leaves the evidence incomplete. The latch timestamp is the CPU observation of NVKMS primary-plane completion on that physical head. It does not measure the instant at which an individual pixel emits light.
- A `linked` row contains one distinct source frame. Its `paths` show which bound inputs and renderer completions led to the latched surface. Bindings alone cannot identify which pixels survived occlusion, overwrites or shader selection. `multiple_sources` retains the frame identities of distinct observed inputs. `partial` retains a source path together with gaps in the other recorded inputs. `incomplete` means the available evidence cannot link a PTS to this head's flip.
- The current NVIDIA presentation mode determines whether a frame requests a primary flip, copies pixels directly into the active aperture, or copies into a private back buffer before a flip. A direct copy to a buffer already being scanned out produces `copy_without_flip`; its head number is an accelerator display-pipe slot, and it does not prove a physical-head flip. A buffered `copy` is only a back-buffer snapshot until the matching per-head `swap` and `latch` are observed. Without them, the analyzer emits `buffered_copy_without_observed_flip` and does not attribute a displayed PTS. `unlinked_source` means the capture contains no observed flip linked to that source. Its `direct_reads` retain uniquely matched consuming operations and their GPU results when available. Dropped log records, untraced buffer/CPU transformations, clear-only passes, reused generations and failed GPU submissions can leave gaps. For an indirect draw, the binding shows the command was recorded. Its GPU-supplied primitive count may still be zero.

Run the offline examples with `PYTHONDONTWRITEBYTECODE=1 python3 tools/test_metal_frame_trace.py`.
