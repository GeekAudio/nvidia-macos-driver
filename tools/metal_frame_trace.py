#!/usr/bin/env python3
"""Join NMFRAME records from one boot. Read macOS log stream/show text on stdin."""
import argparse
from collections import defaultdict
import json
import sys


def part_id(event):
    return (event["pid"], event["session"], event["cb"], event["part"])


FIELDS = {
    "source": "t pid session frame sid seed pts scale epoch",
    "edge": "t pid session cb part draw src srcseed srcplane dst dstplane",
    "write": "t pid session cb part draw sid seed plane pub writer",
    "gpu_done": "t pid session cb part ok",
    "mark": "t pid session cb sid writer",
    "writer_check": "t sid writer head flip valid",
    "copy_check": "t sid writer head flip valid copy_end",
    "copy": "t head sid writer",
    "swap": "t head flip sid writer",
    "latch": "t head flip sid writer",
}


def records(lines):
    for lineno, line in enumerate(lines, 1):
        _, separator, tail = line.partition("NMFRAME ")
        if not separator:
            continue
        pairs = dict(field.split("=", 1) for field in tail.split() if "=" in field)
        kind = pairs.get("event")
        if kind not in FIELDS:
            continue
        try:
            event = {key: int(pairs[key], 0) for key in FIELDS[kind].split()}
        except (KeyError, ValueError) as error:
            raise ValueError(f"invalid {kind} record on line {lineno}: {error}") from error
        if kind == "source":
            event["origin"] = pairs.get("origin", "vt")
        if kind in ("edge", "write"):
            event["role"] = pairs.get("srcrole", "") if kind == "edge" else pairs.get("role", "")
            event["drawkind"] = pairs.get("drawkind", "unknown")
        if kind == "copy":
            event["head_space"] = pairs.get("head_space", "pipe")
            event["route"] = pairs.get("route", "")
            if "flip" in pairs:
                event["flip"] = int(pairs["flip"], 0)
        if kind == "edge":
            event["dstrole"] = pairs.get("dstrole", "")
        yield kind, event


class Capture:
    def __init__(self, lines, origin=None):
        self.sources = defaultdict(list)
        self.versions = defaultdict(list)
        self.outputs = defaultdict(list)
        self.inputs = defaultdict(set)
        self.completed = defaultdict(list)
        self.marks = defaultdict(list)
        self.checks = defaultdict(list)
        self.copy_checks = defaultdict(list)
        self.copies = []
        self.buffered_copies = defaultdict(list)
        self.flips = defaultdict(lambda: {"swap": [], "latch": []})
        seen = set()
        for kind, e in records(lines):
            key = (kind, *e.values())
            if key in seen:  # a record may occur in both input logs
                continue
            seen.add(key)
            if kind == "source":
                if origin is None or e["origin"] == origin:
                    self.sources[e["sid"], e["seed"]].append(e)
            elif kind == "edge":
                self.inputs[part_id(e), e["draw"], e["dst"], e["dstplane"]].add(
                    (e["src"], e["srcseed"], e["srcplane"], e["t"], e["role"], e["dstrole"]))
            elif kind == "write":
                self.outputs[(e["pid"], e["session"], e["cb"]), e["sid"]].append(e)
                if e["pub"] == 1:
                    self.versions[e["sid"], e["seed"], e["plane"]].append(e)
            elif kind == "gpu_done":
                self.completed[part_id(e)].append(e)
            elif kind == "mark":
                self.marks[e["sid"], e["writer"]].append(e)
            elif kind == "writer_check":
                self.checks[e["flip"]].append(e)
            elif kind == "copy_check":
                self.copy_checks[e["head"], e["flip"]].append(e)
            elif kind == "copy":
                if e["route"] == "buffered":
                    self.buffered_copies[e["head"], e.get("flip", 0)].append(e)
                else:
                    self.copies.append(e)
            else:
                self.flips[e["head"], e["flip"]][kind].append(e)

    def lineage(self, writes, deadline, visited):
        paths, gaps = [], set()
        for w in writes:
            part = part_id(w)
            node = (part, w["draw"], w["sid"], w["plane"])
            if node in visited or len(visited) >= 32:
                gaps.add("cyclic_or_deep_dependency")
                continue
            done = self.completed.get(part, ())
            if len(done) != 1 or done[0]["ok"] != 1 or max(w["t"], done[0]["t"]) > deadline:
                gaps.add("missing_failed_or_late_gpu_completion")
                continue
            reads = self.inputs.get(node, ())
            if not reads:
                gaps.add("no_recorded_input")
            for sid, seed, plane, bound, role, dstrole in sorted(reads):
                if len(paths) >= 256:
                    return paths, gaps | {"path_limit"}
                if not sid or bound > done[0]["t"]:
                    gaps.add("invalid_input_or_order")
                    continue
                hop = dict(w, src=sid, srcseed=seed, srcplane=plane, bound=bound,
                           srcrole=role, dstrole=dstrole, gpu_done=done[0]["t"])
                sources = self.sources.get((sid, seed), ())
                prior = self.versions.get((sid, seed, plane), ())
                # A single part can publish several draws together under one seed.
                # Distinct producing parts or source samples cannot share a proof.
                producers = {part_id(x) for x in prior}
                if len(sources) + len(producers) > 1:
                    gaps.add("ambiguous_surface_generation")
                elif sources:
                    src = sources[0]
                    if src["scale"] > 0 and src["frame"] >= 0 and src["t"] <= bound:
                        paths.append({"source": src, "metal": [hop]})
                    else:
                        gaps.add("invalid_pts_or_source_order")
                elif prior:
                    upstream, missing = self.lineage(prior, bound, visited | {node})
                    remaining = 256 - len(paths)
                    paths.extend({"source": p["source"], "metal": p["metal"] + [hop]}
                                 for p in upstream[:remaining])
                    gaps.update(missing)
                    if len(upstream) > remaining:
                        gaps.add("path_limit")
                else:
                    gaps.add("input_generation_unobserved")
        return paths, gaps

    def trace_writer(self, endpoint):
        sid, writer = endpoint["sid"], endpoint["writer"]
        marks = self.marks.get((sid, writer), ())
        if not sid or not writer or len(marks) != 1:
            return [], {"missing_or_conflicting_writer_mark"}
        mark = marks[0]
        cb = (mark["pid"], mark["session"], mark["cb"])
        # The kernel presents the primary scanout surface. A pending write may
        # precede a seed publication for this same draw; retain one observation.
        writes = {}
        for w in self.outputs.get((cb, sid), ()):
            if w["plane"] == 0 and w["t"] <= endpoint["t"]:
                if w["writer"] != writer:
                    return [], {"conflicting_output_writer"}
                node = (w["part"], w["draw"])
                if node not in writes or w["pub"] > writes[node]["pub"]:
                    writes[node] = w
        if not writes or mark["t"] > endpoint["t"]:
            return [], {"missing_writer_publication"}
        return self.lineage(writes.values(), endpoint["t"], set())

    def direct_reads(self):
        # Preserve source-side GPU evidence even when a capture ends before a flip.
        reads = defaultdict(list)
        for (part, draw, dst, dstplane), inputs in self.inputs.items():
            for sid, seed, plane, bound, role, dstrole in sorted(inputs):
                sources = self.sources.get((sid, seed), ())
                if (len(sources) != 1 or not sid or self.versions.get((sid, seed, plane))
                        or sources[0]["t"] > bound):
                    continue
                done = self.completed.get(part, ())
                reads[sid, seed].append({
                    "pid": part[0], "session": part[1], "cb": part[2], "part": part[3],
                    "draw": draw, "srcplane": plane, "srcrole": role, "dst": dst,
                    "dstplane": dstplane, "dstrole": dstrole, "bound": bound,
                    "gpu_done": done[0] if len(done) == 1 and bound <= done[0]["t"] else None,
                })
        return reads

    def report(self):
        linked = set()
        for (head, flip), pair in sorted(self.flips.items()):
            swaps, latches = pair["swap"], pair["latch"]
            copies = self.buffered_copies.get((head, flip), [])
            copy_checks = self.copy_checks.get((head, flip), [])
            row = {"head": head, "flip": flip, **pair, "paths": []}
            gaps = set()
            copy_valid = False
            if copies:
                row["buffered_copy"] = copies
                row["copy_check"] = copy_checks
                if len(copies) != 1:
                    gaps.add("missing_or_conflicting_buffered_copy")
                elif len(copy_checks) != 1:
                    gaps.add("missing_or_conflicting_copy_check")
                else:
                    copied, check = copies[0], copy_checks[0]
                    if (check["valid"] != 1 or not copied["writer"]
                            or (check["sid"], check["writer"], check["head"], check["flip"])
                            != (copied["sid"], copied["writer"], head, flip)
                            or check["copy_end"] != copied["t"] or check["t"] < copied["t"]):
                        gaps.add("invalid_copy_writer_check")
                    else:
                        copy_valid = True
            if len(swaps) != 1 or len(latches) != 1:
                gaps.add("missing_or_conflicting_flip_evidence")
            else:
                swap, latch = swaps[0], latches[0]
                if (not flip or (swap["sid"], swap["writer"]) != (latch["sid"], latch["writer"])
                        or swap["t"] > latch["t"]):
                    gaps.add("invalid_flip_order_or_changed_writer")
                else:
                    if copies:
                        copied = copies[0] if len(copies) == 1 else None
                        if (not copied or not copy_valid or
                                (copied["sid"], copied["writer"], copied["head"], copied.get("flip"))
                                != (swap["sid"], swap["writer"], head, flip) or copied["t"] > swap["t"]):
                            gaps.add("invalid_buffered_copy_flip_order_or_identity")
                        else:
                            row["paths"], gaps = self.trace_writer(latch)
                    else:
                        # Direct flips validate their source writer after the latch observation.
                        checks = self.checks.get(flip, [])
                        row["writer_check"] = checks
                        if (len(checks) != 1 or checks[0]["valid"] != 1 or not latch["writer"]
                                or (checks[0]["sid"], checks[0]["writer"]) != (latch["sid"], latch["writer"])
                                or checks[0]["t"] < latch["t"]):
                            gaps.add("missing_early_or_invalid_writer_check")
                        else:
                            row["paths"], gaps = self.trace_writer(latch)
            sources = {tuple(p["source"].items()) for p in row["paths"]}
            linked.update(sources)
            row["gaps"] = sorted(gaps)
            if len(sources) > 1:
                row["status"] = "multiple_sources"
            elif not sources:
                row["status"] = "incomplete"
            else:
                row["status"] = "partial" if gaps else "linked"
            yield row
        for copy in self.copies:
            paths, gaps = self.trace_writer(copy)
            yield {"copy": copy, "status": "copy_without_flip", "paths": paths, "gaps": sorted(gaps)}
        for key, copies in self.buffered_copies.items():
            if key not in self.flips:
                head, flip = key
                checks = self.copy_checks.get(key, [])
                gaps = {"missing_or_conflicting_flip_evidence"}
                if len(copies) != 1:
                    gaps.add("missing_or_conflicting_buffered_copy")
                if len(checks) != 1:
                    gaps.add("missing_or_conflicting_copy_check")
                # A buffered copy is only a private back-buffer snapshot. Without the matching
                # physical-head swap/latch it proves neither an actual scanout nor a displayed PTS.
                yield {"head": head, "flip": flip, "buffered_copy": copies,
                       "copy_check": checks, "status": "buffered_copy_without_observed_flip",
                       "gaps": sorted(gaps)}
        reads = self.direct_reads()
        for version, versions in self.sources.items():
            for src in versions:
                if tuple(src.items()) not in linked:
                    yield {"unlinked_source": src, "direct_reads": reads.get(version, [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=argparse.FileType("r"), default=sys.stdin)
    parser.add_argument("--source", choices=["vt", "probe"], help="restrict the origin of media PTS records")
    args = parser.parse_args()
    try:
        report = Capture(args.log, args.source)
        count = 0
        for row in report.report():
            print(json.dumps(row, separators=(",", ":")))
            count += 1
        if not count:
            print("No source, copy, swap or latch records in this capture.", file=sys.stderr)
    except ValueError as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
