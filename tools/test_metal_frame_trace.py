"""Offline joins for reused surfaces, failed work and independent display heads."""
from pathlib import Path
import re
import unittest

from metal_frame_trace import Capture, FIELDS


SOURCE = "source t=1 pid=8 session=12 frame=1 sid=71 seed=3 pts=1001 scale=60000 epoch=0"
APP = [
    "edge t=2 pid=9 session=30 cb=3 part=0 draw=1 src=71 srcseed=3 srcplane=0 dst=40 dstplane=0",
    "gpu_done t=3 pid=9 session=30 cb=3 part=0 ok=1",
    "write t=4 pid=9 session=30 cb=3 part=0 draw=1 sid=40 seed=5 plane=0 pub=1 writer=0",
]
COMPOSITOR = [
    "edge t=5 pid=12 session=31 cb=6 part=0 draw=4 src=40 srcseed=5 srcplane=0 dst=42 dstplane=0",
    "mark t=6 pid=12 session=31 cb=6 sid=42 writer=11",
    "gpu_done t=7 pid=12 session=31 cb=6 part=0 ok=1",
    "write t=8 pid=12 session=31 cb=6 part=0 draw=4 sid=42 seed=8 plane=0 pub=0 writer=11",
]
CHECK = "writer_check t=11 sid=42 writer=11 head=0 flip=2 valid=1"
HEAD = [
    "swap t=9 head=0 flip=2 sid=42 writer=11",
    "latch t=10 head=0 flip=2 sid=42 writer=11",
]


def report(events, check=CHECK):
    events = events + ([check] if check else [])
    return list(Capture("prefix NMFRAME event=" + line for line in events).report())


class FrameTraceTests(unittest.TestCase):
    def test_two_heads_same_source_two_processes(self):
        rows = report(list(reversed([SOURCE] + APP + COMPOSITOR + HEAD +
                                   [e.replace("head=0", "head=1") for e in HEAD])))
        self.assertEqual([r["head"] for r in rows], [0, 1])
        for row in rows:
            self.assertEqual(row["gaps"], [])
            path, = row["paths"]
            self.assertEqual(path["source"]["pts"], 1001)
            self.assertEqual([w["sid"] for w in path["metal"]], [40, 42])
            self.assertEqual([w["gpu_done"] for w in path["metal"]], [3, 7])

    def test_missing_or_conflicting_stages_never_complete_a_path(self):
        good = [SOURCE] + APP + COMPOSITOR + HEAD
        edits = [
            [s.replace("t=3 pid=9", "t=6 pid=9") for s in good],  # after consumer binding
            [s.replace("srcseed=5 srcplane=0", "srcseed=5 srcplane=1") for s in good],
            [s.replace("pub=1", "pub=0") for s in good],  # unreleased intermediate version
            [s.replace("pub=0 writer=11", "pub=0 writer=99") for s in good],
            good + [COMPOSITOR[1].replace("cb=6", "cb=7")],  # conflicting writer mark
            good[:-1],                                   # only accepted
            good[:-1] + [HEAD[1].replace("head=0", "head=1")],
            good[:-1] + [HEAD[1].replace("writer=11", "writer=0")],
            [s.replace("scale=60000", "scale=0") for s in good],
            good + [SOURCE.replace("frame=1", "frame=2")],   # same generation
            [s.replace("t=3 pid=9", "t=13 pid=9") for s in good],
            [s.replace("ok=1", "ok=0") for s in good],
            [s.replace("draw=4 src=", "draw=5 src=") for s in good],
            [s.replace("srcseed=5", "srcseed=6") for s in good],
            [s.replace("t=7 pid=12 session=31", "t=7 pid=12 session=99") for s in good],
        ]
        for events in edits:
            with self.subTest(events=events):
                rows = report(events)
                self.assertTrue(any("unlinked_source" in row for row in rows))
                self.assertFalse(any(row.get("paths") for row in rows))

    def test_repeats_and_negative_pts(self):
        events = [SOURCE.replace("pts=1001", "pts=-1001")] + APP + COMPOSITOR + HEAD
        self.assertEqual(report(events), report(events + events))
        self.assertEqual(report(events)[0]["paths"][0]["source"]["pts"], -1001)

    def test_multiple_draws_and_sources(self):
        another = SOURCE.replace("frame=1", "frame=2").replace("sid=71", "sid=72")
        # Two draw calls in one part publish one surface generation.
        draws = [APP[0].replace("draw=1", "draw=2").replace("src=71", "src=72"),
                 APP[2].replace("draw=1", "draw=2")]
        row, = report([SOURCE, another] + APP + draws + COMPOSITOR + HEAD)
        self.assertEqual(row["status"], "multiple_sources")
        self.assertEqual({p["source"]["frame"] for p in row["paths"]}, {1, 2})

    def test_copy_has_paths_but_no_flip_and_unconfirmed_second_head(self):
        events = [SOURCE] + APP + COMPOSITOR + HEAD + [
            HEAD[0].replace("head=0", "head=1"),
            "copy t=10 head=2 sid=42 writer=11"]
        first, second, copy = report(events)
        self.assertEqual(first["status"], "linked")
        self.assertEqual(second["status"], "incomplete")
        self.assertEqual(copy["status"], "copy_without_flip")
        self.assertEqual(copy["paths"][0]["metal"][-1]["srcplane"], 0)
        self.assertNotIn("latch", copy)

    def test_writer_must_be_confirmed_through_each_latch(self):
        events = [SOURCE] + APP + COMPOSITOR + HEAD
        for check in (None, CHECK.replace("valid=1", "valid=0"), CHECK.replace("t=11", "t=9"),
                      CHECK.replace("sid=42", "sid=24"), CHECK.replace("writer=11", "writer=5")):
            with self.subTest(check=check):
                self.assertEqual(report(events, check)[0]["status"], "incomplete")
        other = [HEAD[0].replace("head=0", "head=1"),
                 HEAD[1].replace("head=0", "head=1").replace("t=10", "t=12")]
        self.assertEqual([r["status"] for r in report(events + other)], ["linked", "incomplete"])

    def test_source_only_and_gpu_evidence_without_a_flip(self):
        row, = report([SOURCE] + APP, None)
        self.assertEqual(row["unlinked_source"]["pts"], 1001)
        self.assertEqual(row["direct_reads"][0]["gpu_done"]["t"], 3)
        row, = report([SOURCE], None)
        self.assertEqual(row["direct_reads"], [])

    def test_origin_filter(self):
        events = [SOURCE, SOURCE.replace("pts=1001", "pts=1002") + " origin=probe"] + APP + COMPOSITOR + HEAD + [CHECK]
        chosen, = Capture(["NMFRAME event=" + event for event in events], "probe").report()
        self.assertEqual(chosen["paths"][0]["source"]["pts"], 1002)

    def test_production_log_formats_supply_analyzer_fields(self):
        root = Path(__file__).resolve().parents[1]
        files = ["plugin/NVMTLObjects.m", "kexts/NVRM/accel/nvrm-accel.cpp",
                 "kexts/NVRMFB/fb/nvrm-fb.cpp", "vendor/nvenc/vt/nvencvt_dec.c",
                 "tools/video/metal_frame_probe.m"]
        covered = set()
        for name in files:
            for kind, tail in re.findall(r'"NMFRAME event=(\w+|%s) ([^"]+)"', (root / name).read_text()):
                kinds = ("swap", "latch") if kind == "%s" else (kind,)
                provided = set(re.findall(r"\b(\w+)=", tail))
                for k in kinds:
                    if k in FIELDS:
                        self.assertFalse(set(FIELDS[k].split()) - provided, (name, k, tail))
                        covered.add(k)
        self.assertEqual(covered, set(FIELDS))

    def test_truncated_recognized_event_fails(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            report(["latch t=12 head=1"])


if __name__ == "__main__":
    unittest.main()
