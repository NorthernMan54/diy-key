# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ai/package_detect.py and the package object in the RAM result: settings
(off by default), box logic, the send-once memory, the result entries checked against Protect's
snapshotSchema and ramInferenceSchema (Protect 7.3.74), nl_search's package words
and the multipart part in ucp4_client. A scripted detector stands in for OWLv2; no model loads."""
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import cv2
import numpy as np


from diykey.ai import clip_embed
from diykey.ai import nl_search
from diykey.ai import package_detect
from diykey.ai import package_detect as pd
from diykey.ai import ram_tagger
from diykey.ai.handlers import warmup
from diykey.protocol.ucp4 import state as ucp4_state
from diykey.ai import clip_fetch
from diykey.ai.handlers import recognize
from diykey.ai.handlers import summary
import requests

T0 = 1_790_000_000_000
CAM = "65a1b2c3d4e5f60718293a4b"
ON = {"DIYKEY_PACKAGE_MODEL": "/models/owlv2-package.onnx", "DIYKEY_PACKAGE_CAMERAS": CAM}
SPOT = [450, 780, 40, 50]          # a small parcel on the doorstep, 0..1000
OTHER_SPOT = [100, 780, 40, 50]    # a second parcel, clear of the first
PERSON = [300, 200, 250, 700]


SNAPSHOT_FIELDS = {"clockBestMonotonic": (int, float), "clockBestWall": (int, float),
                   "smartDetectHeatmap": str, "smartDetectSnapshot": str,
                   "smartDetectSnapshotName": str, "smartDetectSnapshotType": str,
                   "trackerID": (int, float)}
OBJECT_TYPES = {"person", "vehicle", "package", "licensePlate", "face", "animal"}


def check_ram_schema(test, res):
    """The parts of ramInferenceSchema's full branch a package touches; raises on a mismatch."""
    for key, kind in (("cameraId", str), ("description", str), ("eventId", str),
                      ("inferBoxMs", (int, float)), ("inferTagMs", (int, float)),
                      ("inferTxtMs", (int, float)), ("keyMomentsTags", list),
                      ("preProcessMs", (int, float)), ("status", str),
                      ("timeElapsedMs", (int, float))):
        test.assertIsInstance(res[key], kind, key)
    for km in res["keyMomentsTags"]:
        test.assertIsInstance(km["keyMomentMs"], (int, float))
        for t in km["tags"]:
            test.assertEqual(set(t), {"tag", "confScore"})
            test.assertIsInstance(t["tag"], str)
            test.assertIsInstance(t["confScore"], (int, float))
        if "confidence" in km:  # z.number().positive().finite().safe()
            test.assertGreater(km["confidence"], 0)
            test.assertLessEqual(abs(km["confidence"]), 2 ** 53 - 1)
        if "imgEmbed" in km:
            test.assertEqual(len(km["imgEmbed"]), 768)
        for snap in km.get("searchSnapshots", ()):
            test.assertEqual(set(snap), set(SNAPSHOT_FIELDS))
            for key, kind in SNAPSHOT_FIELDS.items():
                test.assertIsInstance(snap[key], kind, key)
            test.assertIn(snap["smartDetectSnapshotType"], OBJECT_TYPES)
    for t in res.get("thumbnailTags", ()):
        test.assertTrue({"keyMomentMs", "tags", "trackerID"} <= set(t))
        test.assertTrue(set(t) <= {"keyMomentMs", "tags", "trackerID", "imgEmbed", "reidEmbed"})
        if "imgEmbed" in t:
            test.assertEqual(len(t["imgEmbed"]), 768)


class TestSettings(unittest.TestCase):
    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(pd.enabled())
            self.assertFalse(pd.enabled_for(CAM))

    def test_model_without_cameras_runs_nowhere(self):
        env = {"DIYKEY_PACKAGE_MODEL": "/m.onnx"}
        self.assertTrue(pd.enabled(env))
        self.assertFalse(pd.enabled_for(CAM, env))
        self.assertFalse(pd.enabled_for(CAM, {**env, "DIYKEY_PACKAGE_CAMERAS": " , "}))

    def test_cameras_list(self):
        env = {"DIYKEY_PACKAGE_MODEL": "/m.onnx",
               "DIYKEY_PACKAGE_CAMERAS": f"{CAM.upper()}, other1 other2"}
        self.assertEqual(pd.cameras(env), {CAM, "other1", "other2"})
        self.assertTrue(pd.enabled_for(CAM, env))
        self.assertFalse(pd.enabled_for("someone-else", env))
        self.assertFalse(pd.enabled_for(None, env))

    def test_cameras_without_model_is_off(self):
        self.assertFalse(pd.enabled_for(CAM, {"DIYKEY_PACKAGE_CAMERAS": CAM}))

    def test_min_score(self):
        self.assertEqual(pd.min_score({}), pd.DEFAULT_MIN)
        self.assertEqual(pd.min_score({"DIYKEY_PACKAGE_MIN": "0.3"}), 0.3)
        with self.assertLogs("diykey.package", "WARNING"):
            pd._warned.discard("min")
            self.assertEqual(pd.min_score({"DIYKEY_PACKAGE_MIN": "30"}), pd.DEFAULT_MIN)
        self.assertEqual(pd.min_score({"DIYKEY_PACKAGE_MIN": "x"}), pd.DEFAULT_MIN)

    def test_stricter_without_ram_plus(self):
        env = {"DIYKEY_PACKAGE_MIN": "0.3"}
        self.assertEqual(pd.threshold(True, env), 0.3)
        self.assertAlmostEqual(pd.threshold(False, env), 0.3 + pd.STRICT_EXTRA)

    def test_frames(self):
        self.assertEqual(pd.frame_count({}), 2)
        self.assertEqual(pd.frame_count({"DIYKEY_PACKAGE_FRAMES": "1"}), 1)
        self.assertEqual(pd.frame_count({"DIYKEY_PACKAGE_FRAMES": "9"}), 4)
        self.assertEqual(pd.frame_count({"DIYKEY_PACKAGE_FRAMES": "0"}), 1)
        self.assertEqual(pd.frame_count({"DIYKEY_PACKAGE_FRAMES": "two"}), 2)

    def test_confidence_scale(self):
        self.assertEqual(pd.confidence(0.25, 0.25), 50)
        self.assertEqual(pd.confidence(1.0, 0.25), 100)
        self.assertEqual(pd.confidence(0.625, 0.25), 75)
        self.assertIsInstance(pd.confidence(0.4, 0.25), int)
        self.assertGreaterEqual(pd.confidence(0.0, 0.25), 1)  # the schema wants positive

    def test_tracker_ids_clear_of_face_and_plate(self):
        from diykey.ai import face_recog
        from diykey.ai import lpr
        self.assertEqual(pd.tracker_id(0), 300000)
        self.assertGreater(pd.PACKAGE_TRACKER_OFFSET,
                           max(face_recog.FACE_TRACKER_OFFSET, lpr.PLATE_TRACKER_OFFSET))


class TestBoxes(unittest.TestCase):
    def test_iou_and_covered(self):
        self.assertAlmostEqual(pd.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(pd.iou([0, 0, 10, 10], [5, 0, 10, 10]), 50 / 150)
        self.assertEqual(pd.iou([0, 0, 10, 10], [20, 20, 5, 5]), 0.0)
        self.assertAlmostEqual(pd.covered([0, 0, 10, 10], [5, 0, 100, 100]), 0.5)
        self.assertEqual(pd.covered([0, 0, 0, 10], [0, 0, 10, 10]), 0.0)

    def test_nms_keeps_the_best(self):
        cands = [{"box": [0, 0, 10, 10], "score": 0.3}, {"box": [1, 0, 10, 10], "score": 0.5},
                 {"box": [50, 50, 10, 10], "score": 0.4}]
        self.assertEqual([c["score"] for c in pd.nms(cands)], [0.5, 0.4])

    def test_nms_drops_a_box_nested_in_a_better_one(self):
        # One paper bag seen live as two boxes: IoU ~0.22, but half the smaller is inside the bag.
        bag = {"box": [747, 665, 76, 175], "score": 0.59}
        part = {"box": [782, 748, 59, 126], "score": 0.30}
        self.assertLess(pd.iou(bag["box"], part["box"]), pd.NMS_IOU)
        self.assertEqual(pd.nms([part, bag]), [bag])
        # A looser, weaker box around a parcel goes too.
        loose = {"box": [640, 760, 150, 200], "score": 0.34}
        parcel = {"box": [665, 790, 47, 65], "score": 0.45}
        self.assertEqual(pd.nms([loose, parcel]), [parcel])

    def test_nms_keeps_parcels_side_by_side(self):
        a = {"box": [100, 700, 80, 80], "score": 0.5}
        b = {"box": [170, 700, 80, 80], "score": 0.4}
        self.assertEqual(pd.nms([a, b]), [a, b])

    def test_size(self):
        # 1000x500 frame: 12 px is 12 wide on 0..1000 but 24 tall
        self.assertTrue(pd.size_ok([0, 0, 12, 24], 1000, 500))
        self.assertFalse(pd.size_ok([0, 0, 11, 24], 1000, 500))
        self.assertFalse(pd.size_ok([0, 0, 600, 600], 1000, 500))

    def test_carried_box_is_dropped(self):
        held = {"box": [400, 500, 50, 50]}
        left = {"box": [700, 800, 50, 50]}
        self.assertEqual(pd.not_carried([held, left], [PERSON]), [left])

    def test_frame_boxes_window(self):
        boxes = [{"ts": T0, "coord": PERSON}, {"ts": T0 + 400, "coord": [1, 2, 3, 4]},
                 {"ts": T0 + 2000, "coord": [5, 6, 7, 8]}]
        self.assertEqual(pd.frame_boxes(boxes, T0 + 100), [PERSON, [1, 2, 3, 4]])

    def test_decode(self):
        # Frame 200x100 padded to a 200 px square; columns: package, parcel, doormat.
        roles = ["package", "package", "other"]
        logit = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
        logits = np.array([[logit(0.40), logit(0.10), logit(0.05)],   # package
                           [logit(0.30), logit(0.10), logit(0.70)],   # a doormat
                           [logit(0.05), logit(0.10), logit(0.01)],   # nothing
                           [logit(0.50), logit(0.10), logit(0.01)]])  # in the padding
        boxes = np.array([[0.25, 0.25, 0.1, 0.1], [0.5, 0.25, 0.2, 0.1],
                          [0.1, 0.1, 0.1, 0.1], [0.5, 0.9, 0.1, 0.1]])
        out = pd.decode(logits, boxes, roles, 200, 200, 100, 0.2)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]["score"], 0.40, places=5)
        np.testing.assert_allclose(out[0]["box"], [200, 400, 100, 200], atol=1e-3)


class FakeDetector:
    """candidates() returns scripted boxes per frame (keyed by the frame's fill value)."""

    def __init__(self, by_value):
        self.by_value = by_value
        self.calls = 0

    def candidates(self, img, floor):
        self.calls += 1
        return [dict(c) for c in self.by_value.get(int(img[0, 0, 0]), ())
                if c["score"] >= floor]


class FakeRamPlus:
    _failed = False

    def __init__(self, probs):
        self.probs = probs
        self.calls = 0

    def scores(self, img, names):
        self.calls += 1
        return {n: (self.probs.get(n, 0.0), 0.65) for n in names}


class FakeTagger:
    def __init__(self, dets=()):
        self.dets = list(dets)
        self.plus = None

    def detect(self, img):
        return list(self.dets)


def frame(value=100, w=1000, h=500):
    img = np.full((h, w, 3), value, np.uint8)
    img[..., 2] = (value + 40) % 256  # colour, so the frame counts as daytime
    return img


class TestDevice(unittest.TestCase):
    META = json.dumps({"size": 8, "mean": [0, 0, 0], "std": [1, 1, 1],
                       "prompts": [{"text": "a package", "role": "package"}]})

    def _where(self, device, coreml=True, error=None):
        def runner(where):
            return lambda path, threads: (None, self.META, where)
        with mock.patch.object(pd, "_coreml_available", return_value=coreml), \
                mock.patch.object(pd, "_coreml_runner",
                                  side_effect=error or runner("Core ML GPU")), \
                mock.patch.object(pd, "_ort_runner", side_effect=runner("onnxruntime CPU")):
            det = pd.Detector("/m/owl.onnx", device)
            det._load()
            return det.where

    def test_a_mac_uses_core_ml_unless_the_cpu_is_chosen(self):
        self.assertEqual(self._where(""), "Core ML GPU")
        self.assertEqual(self._where("CPU"), "onnxruntime CPU")
        self.assertEqual(self._where("", coreml=False), "onnxruntime CPU")

    def test_the_cpu_takes_over_when_core_ml_fails(self):
        with self.assertLogs("diykey.package", "WARNING") as logs:
            self.assertEqual(self._where("", error=RuntimeError("no GPU")), "onnxruntime CPU")
        self.assertIn("Core ML unavailable", logs.output[0])

    def test_only_a_mac_has_core_ml(self):
        with mock.patch.object(pd.sys, "platform", "linux"):
            self.assertFalse(pd._coreml_available())

    def test_a_replaced_model_gets_a_new_cache_and_the_old_one_goes(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "owl.onnx")
            with open(path, "wb") as f:
                f.write(b"one")
            os.makedirs(os.path.join(d, ".coreml_cache", "other.onnx-1-2"))
            first = pd._coreml_cache(path)
            self.assertEqual(pd._coreml_cache(path), first)
            with open(path, "wb") as f:
                f.write(b"another")
            second = pd._coreml_cache(path)
            self.assertNotEqual(first, second)
            self.assertEqual(sorted(os.listdir(os.path.join(d, ".coreml_cache"))),
                             sorted([os.path.basename(second), "other.onnx-1-2"]))


class TestFind(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {"DIYKEY_PACKAGE_MIN": "0.25"})
        p.start()
        self.addCleanup(p.stop)

    def test_ram_plus_confirms(self):
        det = FakeDetector({100: [{"box": SPOT, "score": 0.3, "other": 0.1}]})
        found, weak, _ = pd.find(det, [(T0, frame())], [], None,
                                 FakeRamPlus({"package": 0.8}))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["threshold"], 0.25)
        self.assertEqual(found[0]["ram"]["package"], 0.8)

    def test_ram_plus_vetoes(self):
        det = FakeDetector({100: [{"box": SPOT, "score": 0.5, "other": 0.1}]})
        with self.assertLogs("diykey.package", "INFO"):
            found, weak, _ = pd.find(det, [(T0, frame())], [], None,
                                     FakeRamPlus({"package": 0.2, "box": 0.3}))
        self.assertEqual(found, [])
        self.assertEqual(len(weak), 1)  # still keeps a known parcel alive

    def test_without_ram_plus_the_bar_is_higher(self):
        det = FakeDetector({100: [{"box": SPOT, "score": 0.3, "other": 0.1}]})
        found, weak, _ = pd.find(det, [(T0, frame())], [])
        self.assertEqual(found, [])
        det = FakeDetector({100: [{"box": SPOT, "score": 0.4, "other": 0.1}]})
        found, _, _ = pd.find(det, [(T0, frame())], [])
        self.assertEqual(found[0]["threshold"], 0.35)

    def test_protect_person_box_blocks(self):
        det = FakeDetector({100: [{"box": [400, 500, 50, 50], "score": 0.6, "other": 0.1}]})
        found, _, blockers = pd.find(det, [(T0, frame())], [{"ts": T0, "coord": PERSON}])
        self.assertEqual(found, [])
        self.assertEqual(blockers, [PERSON])

    def test_detector_person_blocks(self):
        det = FakeDetector({100: [{"box": [400, 500, 50, 50], "score": 0.6, "other": 0.1}]})
        tagger = FakeTagger([("person", 0.9, (300, 100, 250, 350))])  # pixels of 1000x500
        found, _, _ = pd.find(det, [(T0, frame())], [], tagger)
        self.assertEqual(found, [])

    def test_merged_across_frames(self):
        det = FakeDetector({100: [{"box": SPOT, "score": 0.4, "other": 0.1}],
                            110: [{"box": [452, 781, 40, 50], "score": 0.5, "other": 0.1},
                                  {"box": [100, 800, 40, 40], "score": 0.45, "other": 0.1}]})
        found, _, _ = pd.find(det, [(T0, frame(100)), (T0 + 1000, frame(110))], [])
        self.assertEqual([(c["ms"], c["score"]) for c in found],
                         [(T0 + 1000, 0.5), (T0 + 1000, 0.45)])

    def test_ram_plus_checks_are_capped(self):
        # A pile of parcels: RAM++ stops once enough have passed.
        boxes = [{"box": [100 * i, 100, 50, 50], "score": 0.5 - i / 100, "other": 0.1}
                 for i in range(9)]
        plus = FakeRamPlus({"package": 0.9})
        found, weak, _ = pd.find(FakeDetector({100: boxes}), [(T0, frame())], [], None, plus)
        self.assertEqual(len(found), pd.MAX_PACKAGES)
        self.assertEqual(plus.calls, pd.MAX_PACKAGES)
        plus = FakeRamPlus({"package": 0.1})
        with self.assertLogs("diykey.package", "INFO"):
            found, weak, _ = pd.find(FakeDetector({100: boxes}), [(T0, frame())], [], None, plus)
        self.assertEqual((len(found), plus.calls, len(weak)), (0, pd.MAX_CHECKS, 9))

    def test_tiny_box_dropped(self):
        det = FakeDetector({100: [{"box": [10, 10, 5, 5], "score": 0.9, "other": 0.1}]})
        self.assertEqual(pd.find(det, [(T0, frame())], [])[0], [])


def unit(*v):
    a = np.asarray(v, np.float32)
    return a / np.linalg.norm(a)


BROWN, WHITE = unit(1, 0.2, 0), unit(0, 0.2, 1)


def pkg(box=SPOT, fp=BROWN, mode="day"):
    return {"box": list(box), "fp": fp, "mode": mode}


class TestSendOnce(unittest.TestCase):
    def test_new_then_still_there(self):
        new, mem = pd.match([], [pkg()], [], T0, [])
        self.assertEqual(len(new), 1)
        new, mem = pd.match(mem, [pkg([452, 779, 41, 50])], [], T0 + 60000, [])
        self.assertEqual(new, [])
        self.assertEqual(len(mem), 1)
        self.assertEqual(mem[0]["last_ms"], T0 + 60000)

    def test_different_parcel_same_spot_is_new(self):
        _, mem = pd.match([], [pkg()], [], T0, [])
        new, mem = pd.match(mem, [pkg(fp=WHITE)], [], T0 + 60000, [])
        self.assertEqual(len(new), 1)

    def test_other_lighting_matches_on_the_box(self):
        _, mem = pd.match([], [pkg()], [], T0, [])
        new, mem = pd.match(mem, [pkg(fp=WHITE, mode="night")], [], T0 + 60000, [])
        self.assertEqual(new, [])
        self.assertEqual(set(mem[0]["fp"]), {"day", "night"})

    def test_no_fingerprint_needs_a_closer_box(self):
        _, mem = pd.match([], [pkg(fp=None)], [], T0, [])
        new, _ = pd.match(mem, [pkg([470, 790, 40, 50], fp=None)], [], T0 + 1, [])
        self.assertEqual(len(new), 1)  # IoU ~0.4 < BLIND_IOU
        new, _ = pd.match(mem, [pkg([452, 780, 40, 50], fp=None)], [], T0 + 1, [])
        self.assertEqual(new, [])

    def test_forgotten_after_empty_events_then_sent_again(self):
        _, mem = pd.match([], [pkg()], [], T0, [])
        for i in range(1, pd.MISSING_EVENTS):
            _, mem = pd.match(mem, [], [], T0 + i, [])
            self.assertEqual(len(mem), 1)
        _, mem = pd.match(mem, [], [], T0 + 99, [])
        self.assertEqual(mem, [])
        new, _ = pd.match(mem, [pkg()], [], T0 + 100, [])
        self.assertEqual(len(new), 1)

    def test_hidden_spot_is_not_empty(self):
        _, mem = pd.match([], [pkg()], [], T0, [])
        for i in range(1, pd.MISSING_EVENTS + 2):
            _, mem = pd.match(mem, [], [], T0 + i, [[400, 700, 200, 300]])
        self.assertEqual(mem[0]["missing"], 0)

    def test_weak_box_keeps_it(self):
        _, mem = pd.match([], [pkg()], [], T0, [])
        for i in range(1, pd.MISSING_EVENTS + 2):
            _, mem = pd.match(mem, [], [{"box": SPOT}], T0 + i, [])
        self.assertEqual(len(mem), 1)

    def test_reserved_spot_is_not_counted_empty(self):
        _, mem = pd.match([], [pkg()], [], T0, [])
        mem[0]["pending"] = {"id": "x", "ms": 0}
        for i in range(1, pd.MISSING_EVENTS + 2):
            _, mem = pd.match(mem, [], [], T0 + i, [])
        self.assertEqual(mem[0]["missing"], 0)

    def test_old_entries_expire(self):
        _, mem = pd.match([], [pkg()], [], T0, [])
        new, mem = pd.match(mem, [pkg()], [], T0 + pd.KEEP_MS + 1, [])
        self.assertEqual(len(new), 1)
        self.assertEqual(len(mem), 1)


class TestObserve(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.frames = {}
        for i, v in enumerate((100, 110)):
            path = os.path.join(self.d, f"{i}.jpg")
            cv2.imwrite(path, frame(v))
            self.frames[T0 + 1000 * i] = path
        # JPEG moves the fill value a little; key both on what cv2 reads back.
        vals = [int(cv2.imread(p)[0, 0, 0]) for p in self.frames.values()]
        self.det = FakeDetector({vals[1]: [{"box": SPOT, "score": 0.5, "other": 0.1}]})
        for target, attr, value in (
                (pd, "detector", mock.Mock(return_value=self.det)),
                (clip_embed, "image_embed", mock.Mock(return_value=list(unit(*range(1, 769))))),
                (clip_embed, "enabled", mock.Mock(return_value=True)),
                (pd, "_state_dir", self.d),
                (pd, "_reserved", set())):
            p = mock.patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, ON)
        p.start()
        self.addCleanup(p.stop)

    def _observe(self, event="ev1", camera=CAM, frames=None):
        return pd.observe(self.d, camera, event, frames or self.frames, [], FakeTagger())

    def _other_parcel_frames(self):
        """Frames in which the detector sees a parcel at OTHER_SPOT only."""
        path = os.path.join(self.d, "other.jpg")
        cv2.imwrite(path, frame(160))
        self.det.by_value[int(cv2.imread(path)[0, 0, 0])] = [
            {"box": OTHER_SPOT, "score": 0.5, "other": 0.1}]
        return {T0 + 5000: path}

    def _memory(self):
        with open(pd._path(self.d, CAM), encoding="utf-8") as f:
            return json.load(f)

    def test_camera_not_listed(self):
        self.assertEqual(self._observe(camera="elsewhere").packages, [])
        self.assertEqual(self.det.calls, 0)

    def test_off_without_model(self):
        with mock.patch.dict(os.environ, {"DIYKEY_PACKAGE_MODEL": ""}):
            self.assertEqual(self._observe().packages, [])
        self.assertEqual(self.det.calls, 0)

    def test_sent_once_after_commit(self):
        first = self._observe("ev1")
        self.assertEqual(len(first.packages), 1)
        p = first.packages[0]
        self.assertEqual(p["trackerID"], 300000)
        self.assertEqual(p["keyMomentMs"], T0 + 1000)
        self.assertGreaterEqual(p["confidence"], 50)
        self.assertTrue(p["jpeg"].startswith(b"\xff\xd8"))
        self.assertFalse(pd.label_seen())
        first.commit()
        self.assertTrue(pd.label_seen())
        with self.assertLogs("diykey.package", "INFO") as cm:
            self.assertEqual(self._observe("ev2").packages, [])
        self.assertIn("still there", "\n".join(cm.output))

    def test_released_is_sent_again(self):
        first = self._observe("ev1")
        self.assertEqual(len(first.packages), 1)
        first.release()
        self.assertEqual(self._memory()["entries"], [])
        self.assertEqual(len(self._observe("ev2").packages), 1)

    def test_reserved_while_in_flight(self):
        first = self._observe("ev1")
        self.assertEqual(len(first.packages), 1)
        self.assertEqual(self._observe("ev2").packages, [])

    def test_reservation_from_an_earlier_run_is_dropped(self):
        self.assertEqual(len(self._observe("ev1").packages), 1)
        pd._reserved.clear()  # the process restarted before the POST
        self.assertEqual(len(self._observe("ev2").packages), 1)

    def test_unsettled_reservation_lapses(self):
        self.assertEqual(len(self._observe("ev1").packages), 1)
        later = pd.time.time() + pd.PENDING_MS / 1000 + 1
        with mock.patch.object(pd.time, "time", return_value=later):
            self.assertEqual(len(self._observe("ev2").packages), 1)

    def test_concurrent_events_send_a_parcel_once(self):
        # Both events finish detection together, then race for the memory.
        gate = threading.Barrier(2)

        def embed(img):
            gate.wait(5)
            return list(unit(*range(1, 769)))

        out = {}

        def run(event):
            out[event] = self._observe(event)

        with mock.patch.object(clip_embed, "image_embed", embed):
            threads = [threading.Thread(target=run, args=(e,)) for e in ("ev1", "ev2")]
            for t in threads:
                t.start()
            for t in threads:
                t.join(10)
        self.assertEqual(sum(len(d.packages) for d in out.values()), 1)
        for d in out.values():
            d.commit()
        mem = self._memory()
        self.assertEqual(len(mem["entries"]), 1)
        self.assertNotIn("pending", mem["entries"][0])
        self.assertEqual(sorted(mem["events"]), ["ev1", "ev2"])
        self.assertEqual(self._observe("ev3").packages, [])

    def test_two_parcels_in_overlapping_events_both_kept(self):
        first = self._observe("ev1")
        second = self._observe("ev2", frames=self._other_parcel_frames())
        self.assertEqual(len(first.packages), 1)
        self.assertEqual(len(second.packages), 1)
        second.commit()
        first.commit()
        mem = self._memory()
        self.assertEqual(sorted(e["box"][0] for e in mem["entries"]), [100, 450])
        self.assertFalse(any("pending" in e for e in mem["entries"]))
        self.assertEqual(self._observe("ev3").packages, [])
        self.assertEqual(self._observe("ev4", frames=self._other_parcel_frames()).packages, [])

    def test_release_keeps_another_events_parcel(self):
        first = self._observe("ev1")
        second = self._observe("ev2", frames=self._other_parcel_frames())
        second.commit()
        first.release()
        self.assertEqual([e["box"][0] for e in self._memory()["entries"]], [100])
        self.assertEqual(len(self._observe("ev3").packages), 1)

    def test_same_event_twice(self):
        self._observe("ev1").commit()
        self.det.by_value.clear()
        with self.assertLogs("diykey.package", "INFO") as cm:
            self.assertEqual(self._observe("ev1").packages, [])
        self.assertIn("already saw", "\n".join(cm.output))

    def test_only_the_last_frames(self):
        with mock.patch.dict(os.environ, {"DIYKEY_PACKAGE_FRAMES": "1"}):
            self._observe()
        self.assertEqual(self.det.calls, 1)

    def test_errors_are_contained(self):
        self.det.candidates = mock.Mock(side_effect=RuntimeError("boom"))
        with self.assertLogs("diykey.package", "WARNING"):
            self.assertEqual(self._observe().packages, [])


class FakeRamTagger:
    plus = None

    def tag_frame(self, img):
        return [{"tag": "person", "confScore": 0.9}]


def a_package(i=0):
    return {"trackerID": pd.tracker_id(i), "keyMomentMs": T0 + 1000, "box": SPOT, "score": 0.5,
            "confidence": 67, "tags": [{"tag": "package", "confScore": 0.8},
                                       {"tag": "cardboard box", "confScore": 0.7},
                                       {"tag": "box", "confScore": 0.67}],
            "imgEmbed": [0.0] * 767 + [1.0], "jpeg": b"\xff\xd8jpeg"}


class TestResult(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "f.jpg")
        cv2.imwrite(self.path, np.full((100, 200, 3), 120, np.uint8))
        p = mock.patch.object(clip_embed, "blend", side_effect=lambda v, tags: v)
        p.start()
        self.addCleanup(p.stop)

    def _result(self, packages):
        return ram_tagger.build_result(FakeRamTagger(), CAM, "ev1", {T0 + 1000: self.path},
                                       packages=packages)

    def test_without_packages_no_snapshots(self):
        res = self._result(None)
        self.assertNotIn("searchSnapshots", json.dumps(res))
        self.assertEqual(res["description"], "Person detected.")

    def test_package_object(self):
        res = self._result([a_package()])
        check_ram_schema(self, json.loads(json.dumps(res)))
        frame_km, km = res["keyMomentsTags"]
        self.assertNotIn("searchSnapshots", frame_km)
        self.assertEqual(km["keyMomentMs"], T0 + 1000)
        self.assertEqual(km["confidence"], 67)
        self.assertIsInstance(km["confidence"], int)  # read as (attributes->>'confidence')::int
        self.assertNotIn("imgEmbed", km)
        self.assertEqual([t["tag"] for t in km["tags"]], ["package", "cardboard box", "box"])
        snap, = km["searchSnapshots"]
        self.assertEqual(snap, {
            "clockBestMonotonic": T0 + 1000, "clockBestWall": T0 + 1000,
            "smartDetectHeatmap": "", "smartDetectSnapshot": f"/tmp/{CAM}_300000.jpg",
            "smartDetectSnapshotName": "", "smartDetectSnapshotType": "package",
            "trackerID": 300000})
        # Protect finds the new object by trackerId and detectedAt == clockBestWall.
        thumb, = res["thumbnailTags"]
        self.assertEqual(thumb["trackerID"], snap["trackerID"])
        self.assertEqual(thumb["keyMomentMs"], snap["clockBestWall"])
        self.assertEqual(len(thumb["imgEmbed"]), 768)
        self.assertEqual(thumb["tags"], km["tags"])
        self.assertEqual(res["description"], "Person and package detected.")

    def test_two_packages_two_parts(self):
        pkgs = [a_package(0), a_package(1)]
        res = self._result(pkgs)
        ids = [km["searchSnapshots"][0]["trackerID"] for km in res["keyMomentsTags"][1:]]
        self.assertEqual(ids, [300000, 300001])
        self.assertEqual(set(pd.images(pkgs)), {"300000", "300001"})

    def test_without_clip_tile_only(self):
        p = a_package()
        p["imgEmbed"] = None
        res = self._result([p])
        self.assertNotIn("thumbnailTags", res)
        self.assertEqual(len(res["keyMomentsTags"][1]["searchSnapshots"]), 1)

    def test_scene_filter_keeps_the_package(self):
        from diykey.ai import scene_memory
        scene = scene_memory.EventScene()
        scene.hide = {"vehicle"}
        res = scene_memory.filter_result(self._result([a_package()]), scene)
        self.assertEqual(res["keyMomentsTags"][1]["searchSnapshots"][0]["trackerID"], 300000)
        self.assertEqual(res["description"], "Person and package detected.")


class TestRamPlusScores(unittest.TestCase):
    def test_raw_scores_whatever_the_vocabulary(self):
        rp = ram_tagger.RamPlus("/none.onnx", vocab=set())
        rp.names = ["person", "package", "box"]
        rp.thresholds = np.array([0.7, 0.65, 0.8], np.float32)
        rp.keep = np.array([True, False, False])
        rp._session = mock.Mock()
        rp._session.get_inputs.return_value = [mock.Mock(name="image")]
        rp._session.run.return_value = [np.array([[0.9, 0.7, 0.1]], np.float32)]
        img = np.zeros((50, 50, 3), np.uint8)
        got = rp.scores(img, ("package", "box", "cardboard box"))
        self.assertEqual(set(got), {"package", "box"})
        self.assertAlmostEqual(got["package"][0], 0.7, places=5)
        self.assertAlmostEqual(got["package"][1], 0.65, places=5)
        self.assertEqual(list(rp.tags(img)), ["person"])  # tags() still keeps Protect's words
        self.assertEqual(pd.ram_check(rp, img)[0], True)


def _rule_tags(reply):
    return {t for k in reply["keyTags"] for t in k["tags"]}


class TestSearchWords(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        for target, attr, value in ((pd, "_state_dir", self.d),
                                    (clip_embed, "text_embed", mock.Mock(return_value=[]))):
            p = mock.patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, {"DIYKEY_RAM_TAGS": ""})
        p.start()
        self.addCleanup(p.stop)
        nl_search._vocab = None
        self.addCleanup(setattr, nl_search, "_vocab", None)

    def test_bare_package_hybrid_until_protect_has_the_label(self):
        reply = nl_search.parse("package")
        self.assertEqual(reply["objectTypes"], ["package"])
        self.assertEqual(_rule_tags(reply), {"package"})
        self.assertFalse(reply["exact_match"])
        pd.mark_label_seen()
        self.assertTrue(nl_search.parse("package")["exact_match"])

    def test_parcels_at_the_door(self):
        pd.mark_label_seen()
        reply = nl_search.parse("parcels at the door")
        self.assertEqual(reply["objectTypes"], ["package"])
        self.assertIn({"matchedWord": "parcels", "tags": ["package"]}, reply["keyTags"])
        self.assertFalse(reply.get("exact_match", False))

    def test_plural_and_alias(self):
        for word in ("packages", "parcel"):
            with self.subTest(word=word):
                reply = nl_search.parse(word)
                self.assertEqual(_rule_tags(reply), {"package"})
                self.assertEqual(reply["objectTypes"], ["package"])
                self.assertFalse(reply["exact_match"])  # only the bare object word itself

    def test_other_objects_unchanged(self):
        self.assertEqual(nl_search.parse("car")["objectTypes"], ["vehicle"])
        self.assertTrue(nl_search.parse("car")["exact_match"])
        self.assertEqual(nl_search.parse("person with a box")["objectTypes"], ["person"])


class TestRecognizePost(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.frames = {}

        def extract(clip, start, moments):
            out = {}
            for ms in moments:
                path = os.path.join(self.d, f"{int(ms)}.jpg")
                cv2.imwrite(path, np.full((40, 60, 3), 100, np.uint8))
                out[int(ms)] = path
            return out

        self.post = mock.Mock(return_value=mock.Mock(status_code=200, text="{}"))
        self.delivery = pd.Delivery([a_package()])
        self.delivery.commit = mock.Mock()
        self.delivery.release = mock.Mock()
        self.observe = mock.Mock(return_value=self.delivery)
        for target, attr, value in (
                (ucp4_state, "STATE_DIR", self.d),
                (clip_fetch, "fetch_clip", mock.Mock(return_value="/x.mp4")),
                (clip_fetch, "extract_frames", extract),
                (clip_fetch, "prune", mock.Mock()),
                (warmup, "_get_tagger", mock.Mock(return_value=FakeRamTagger())),
                (package_detect, "observe", self.observe),
                (clip_embed, "image_embed", mock.Mock(return_value=None)),
                (clip_embed, "blend", mock.Mock(side_effect=lambda v, tags: v)),
                (requests, "post", self.post)):
            p = mock.patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, {"DIYKEY_VLM_QUEUE": "0", "DIYKEY_SCENE_MEMORY": "0"})
        p.start()
        self.addCleanup(p.stop)

    def _body(self):
        return {"camera": CAM, "event": "ev1", "start": T0, "end": T0 + 5000,
                "reqUrl": "/internal/aiprocessors/video/export?format=ubv",
                "resUrl": "/internal/aiprocessors/recognize-anything",
                "keyMoments": [T0 + 1000], "thumbnailMs": [T0 + 1000],
                "thumbnailMeta": [{"ts": T0 + 1000, "roi": {"coord": PERSON,
                                                            "objectType": "person",
                                                            "trackerID": 7}}]}

    def _run(self):
        recognize._handle_recognize("192.0.2.1", "m", self._body())

    def test_part_named_by_tracker_and_committed(self):
        self._run()
        files = self.post.call_args.kwargs["files"]
        self.assertEqual(files["300000"], ("300000.jpg", b"\xff\xd8jpeg", "image/jpeg"))
        ram = json.loads(files["ram"][1])
        check_ram_schema(self, ram)
        self.assertEqual(ram["keyMomentsTags"][-1]["searchSnapshots"][0]["trackerID"], 300000)
        self.delivery.commit.assert_called_once()
        self.delivery.release.assert_not_called()
        blockers = self.observe.call_args.args[4]
        self.assertEqual(blockers, [{"ts": T0 + 1000, "coord": PERSON}])

    def test_not_committed_when_protect_refuses(self):
        self.post.return_value = mock.Mock(status_code=400, text="bad")
        self._run()
        self.delivery.commit.assert_not_called()
        self.delivery.release.assert_called_once()

    def test_blockers_from_every_meta(self):
        body = {"start": T0, "roiMeta": [{"ts": T0, "roi": [
                    {"coord": [1, 2, 3, 4], "objectType": "car"},
                    {"coord": [5, 6, 7, 8], "objectType": "dog"}]}],
                "personMeta": [{"ts": 500, "roi": {"coord": [9, 9, 9, 9]}}]}
        self.assertEqual(summary._package_blockers(body),
                         [{"ts": T0, "coord": [1, 2, 3, 4]},
                          {"ts": T0 + 500, "coord": [9, 9, 9, 9]}])


if __name__ == "__main__":
    unittest.main()
