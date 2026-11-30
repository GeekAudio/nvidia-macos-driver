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
BUFFERED_COPY = "copy t=8 head=0 sid=42 writer=11 flip=2 route=buffered"
COPY_CHECK = "copy_check t=9 sid=42 writer=11 head=0 flip=2 valid=1 copy_end=8"
HEAD = [
    "swap t=9 head=0 flip=2 sid=42 writer=11",
    "latch t=10 head=0 flip=2 sid=42 writer=11",
]


def report(events, check=CHECK, copy_check=None):
    events = events + ([check] if check else [])
    events += [copy_check] if copy_check else []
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

    def test_buffered_copy_without_flip_never_attributes_a_displayed_pts(self):
        events = [BUFFERED_COPY,
                  "copy t=9 head=0 sid=42 writer=11 route=buffered"]
        rows = report([SOURCE] + APP + COMPOSITOR + events, check=None)
        orphans = [row for row in rows if row.get("status") == "buffered_copy_without_observed_flip"]
        self.assertEqual([row["flip"] for row in orphans], [2, 0])
        for orphan in orphans:
            self.assertNotIn("paths", orphan)
            self.assertIn("missing_or_conflicting_copy_check", orphan["gaps"])

    def test_buffered_copy_links_to_its_actual_flip_in_either_check_order(self):
        earlier = [SOURCE] + APP + COMPOSITOR + [BUFFERED_COPY, COPY_CHECK,
            "swap t=10 head=0 flip=2 sid=42 writer=11",
            "latch t=11 head=0 flip=2 sid=42 writer=11"]
        later = [SOURCE] + APP + COMPOSITOR + [
            "copy t=9 head=0 sid=42 writer=11 flip=2 route=buffered",
            "swap t=10 head=0 flip=2 sid=42 writer=11",
            "latch t=11 head=0 flip=2 sid=42 writer=11",
            "copy_check t=12 sid=42 writer=11 head=0 flip=2 valid=1 copy_end=9"]
        for events in (earlier, later):
            with self.subTest(events=events):
                row, = report(events, check=None)
                self.assertEqual(row["status"], "linked")
                self.assertEqual(row["paths"][0]["source"]["pts"], 1001)
                self.assertLessEqual(row["buffered_copy"][0]["t"], row["swap"][0]["t"])
                self.assertGreaterEqual(row["copy_check"][0]["t"], row["buffered_copy"][0]["t"])

    def test_replaced_queued_copy_does_not_follow_the_new_slot_contents(self):
        events = [SOURCE] + APP + COMPOSITOR + [
            "copy t=8 head=0 sid=42 writer=11 flip=2 route=buffered",
            "copy_check t=9 sid=42 writer=11 head=0 flip=2 valid=1 copy_end=8",
            "copy t=12 head=0 sid=42 writer=11 flip=3 route=buffered",
            "copy_check t=13 sid=42 writer=11 head=0 flip=3 valid=1 copy_end=12",
            "swap t=14 head=0 flip=3 sid=42 writer=11",
            "latch t=15 head=0 flip=3 sid=42 writer=11"]
        rows = report(events, check=None)
        linked = [row for row in rows if row.get("status") == "linked"]
        orphaned = [row for row in rows if row.get("status") == "buffered_copy_without_observed_flip"]
        self.assertEqual([row["flip"] for row in linked], [3])
        self.assertEqual([row["buffered_copy"][0]["flip"] for row in orphaned], [2])
        self.assertNotIn("paths", orphaned[0])

    def test_buffered_copy_requires_matching_head_surface_and_copy_end(self):
        prefix = [SOURCE] + APP + COMPOSITOR
        tail = [
            "swap t=10 head=0 flip=2 sid=42 writer=11",
            "latch t=11 head=0 flip=2 sid=42 writer=11"]
        invalid = [
            (BUFFERED_COPY.replace("sid=42", "sid=99"), COPY_CHECK.replace("sid=42", "sid=99")),
            (BUFFERED_COPY.replace("writer=11", "writer=0"), COPY_CHECK.replace("writer=11", "writer=0")),
            (BUFFERED_COPY, COPY_CHECK.replace("valid=1", "valid=0")),
            (BUFFERED_COPY, COPY_CHECK.replace("copy_end=8", "copy_end=7")),
            (BUFFERED_COPY, COPY_CHECK.replace("t=9", "t=7")),
            (BUFFERED_COPY.replace("head=0", "head=1"), COPY_CHECK.replace("head=0", "head=1")),
        ]
        for copied, checked in invalid:
            with self.subTest(copied=copied, checked=checked):
                rows = report(prefix + [copied] + tail, check=None, copy_check=checked)
                row = next(row for row in rows if row.get("head") == 0 and row.get("flip") == 2)
                self.assertEqual(row["status"], "incomplete")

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
        self.assertIn("route=buffered", (root / "kexts/NVRMFB/fb/nvrm-fb.cpp").read_text())

    def test_truncated_recognized_event_fails(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            report(["latch t=12 head=1"])


if __name__ == "__main__":
    unittest.main()
