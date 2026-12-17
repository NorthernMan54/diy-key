# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the web UI settings catalog."""
import os
import subprocess
import re
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

from diykey.protocol.ucp4 import flags as feature_flags
from diykey.core import env_schema
from diykey.core import features


class TestCatalog(unittest.TestCase):
    def test_twelve_modules_and_unique_keys(self):
        self.assertEqual(len(env_schema.MODULES), 11)
        keys = [spec["key"] for spec in env_schema.SETTINGS.values()]
        self.assertEqual(len(keys), len(set(keys)))
        for module in env_schema.MODULES:
            for spec in module["settings"]:
                self.assertIn(spec["key"], env_schema.SETTINGS)

    def test_module_state_and_readiness(self):
        values = {
            "DIYKEY_RAM_MODEL": "/models/detector.onnx",
            "DIYKEY_CLIP_MODEL": "",
            "DIYKEY_FACE_ENHANCE_MODEL": "",
            "DIYKEY_VLM": "openai",
            "DIYKEY_VLM_URL": "http://127.0.0.1:8000/v3/chat/completions",
            "DIYKEY_STT": "off",
            "DIYKEY_REID_MODEL": "",
        }
        rows = {row["id"]: row for row in features.describe_modules(values, lambda _: True)}
        self.assertTrue(rows["tags"]["on"])
        self.assertTrue(rows["tags"]["ready"])
        self.assertTrue(rows["face"]["on"])
        self.assertFalse(rows["enhance"]["ready"])
        self.assertFalse(rows["reid"]["on"])
        self.assertTrue(rows["vlm"]["on"])
        self.assertTrue(rows["vlm"]["ready"])
        self.assertFalse(rows["stt"]["on"])

    def test_off_model_path_is_off(self):
        # The loaders read 0/off in a model path as off (core.config.model_path).
        values = {"DIYKEY_RAM_MODEL": "0", "DIYKEY_REID_MODEL": "off",
                  "DIYKEY_PACKAGE_MODEL": "no", "DIYKEY_E5_MODEL": "false"}
        rows = {row["id"]: row for row in features.describe_modules(values)}
        for mid in ("tags", "reid", "package", "e5"):
            self.assertFalse(rows[mid]["on"], mid)
            self.assertFalse(rows[mid]["ready"], mid)

    def test_missing_model_is_not_ready(self):
        values = {
            "DIYKEY_RAM_MODEL": "/nonexistent/detector.onnx",
            "DIYKEY_FACE_MODELS": "/nonexistent/faces",
            "DIYKEY_FACE_ENHANCE_MODEL": "/nonexistent/gfpgan.onnx",
            "DIYKEY_REID_MODEL": "/nonexistent/reid.onnx",
            "DIYKEY_E5_MODEL": "/nonexistent/e5",
            "DIYKEY_LPR_OCR_MODEL": "/nonexistent/ocr",
            "DIYKEY_VLM": "mlx",
            "DIYKEY_VLM_MODEL": "/nonexistent/vlm",
        }
        rows = {row["id"]: row for row in features.describe_modules(values, lambda _: False)}
        for mid in ("tags", "face", "enhance", "reid", "e5", "lpr", "vlm"):
            self.assertTrue(rows[mid]["on"], mid)
            self.assertFalse(rows[mid]["ready"], mid)
            self.assertIn("/nonexistent/", rows[mid]["ready_detail"], mid)
        self.assertTrue(rows["clip"]["ready"])  # falls back to open_clip

    def test_model_ready_when_its_files_exist(self):
        with tempfile.TemporaryDirectory() as d:
            detector = os.path.join(d, "detector.onnx")
            gfpgan = os.path.join(d, "gfpgan.onnx")
            for path in (detector, gfpgan) + tuple(
                    os.path.join(d, name) for name in env_schema.FACE_FILES):
                open(path, "w").close()
            rows = {row["id"]: row for row in features.describe_modules({
                "DIYKEY_RAM_MODEL": detector, "DIYKEY_FACE_MODELS": d,
                "DIYKEY_FACE_ENHANCE_MODEL": gfpgan, "DIYKEY_E5_MODEL": d,
            })}
        for mid in ("tags", "face", "enhance", "e5"):
            self.assertTrue(rows[mid]["ready"], mid)
            self.assertEqual(rows[mid]["ready_detail"], "", mid)

    def test_face_needs_both_files(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, env_schema.FACE_FILES[0]), "w").close()
            face = next(row for row in features.describe_modules({"DIYKEY_FACE_MODELS": d})
                        if row["id"] == "face")
        self.assertFalse(face["ready"])
        self.assertIn(env_schema.FACE_FILES[1], face["ready_detail"])

    def test_switched_off_model_is_off_not_ready(self):
        values = {"DIYKEY_RAM_MODEL": "0", "DIYKEY_FACE_ENHANCE_MODEL": "off",
                  "DIYKEY_REID_MODEL": "off", "DIYKEY_FACE_MODELS": "0"}
        rows = {row["id"]: row for row in features.describe_modules(values, lambda _: True)}
        for mid in ("tags", "reid"):
            self.assertFalse(rows[mid]["on"], mid)
        for mid in ("tags", "reid", "enhance", "face"):
            self.assertFalse(rows[mid]["ready"], mid)
            self.assertTrue(rows[mid]["ready_detail"].endswith("is off"), mid)

    def test_model_names_are_not_checked_as_paths(self):
        values = {"DIYKEY_VLM": "mlx", "DIYKEY_VLM_MODEL": "mlx-community/some-vlm",
                  "DIYKEY_LPR_OCR_MODEL": "cct-s-v2-global-model"}
        rows = {row["id"]: row for row in features.describe_modules(values, lambda _: False)}
        self.assertTrue(rows["vlm"]["ready"])
        self.assertTrue(rows["lpr"]["ready"])

    def test_boolean_defaults_are_effective(self):
        rows = {row["id"]: row for row in features.describe_modules({})}
        person = next(s for s in rows["reid"]["settings"]
                      if s["key"] == "DIYKEY_PERSON_REID")
        self.assertTrue(person["set"])
        deep = next(s for s in rows["vlm"]["settings"] if s["key"] == "DIYKEY_DEEP_MODE")
        self.assertFalse(deep["set"])
        self.assertTrue(rows["face"]["on"])       # flags default on
        self.assertFalse(rows["tags"]["on"])      # a path is required
        scale = next(s for s in rows["enhance"]["settings"]
                     if s["key"] == "DIYKEY_FACE_ENHANCE_SCALE")
        self.assertEqual(scale["value"], "2")
        self.assertFalse(scale["set"])

    def test_validate_bool_int_float_select(self):
        self.assertEqual(env_schema.validate("DIYKEY_FACE", "off"), ("0", ""))
        self.assertEqual(env_schema.validate("DIYKEY_FACE", "yes"), ("1", ""))
        self.assertEqual(env_schema.validate("DIYKEY_FACE", True), ("1", ""))
        self.assertEqual(env_schema.validate("DIYKEY_FACE_MIN_PX", "64"), ("64", ""))
        self.assertIn("at least", env_schema.validate("DIYKEY_FACE_MIN_PX", "-1")[1])
        self.assertEqual(env_schema.validate("DIYKEY_FACE_THRESH", "0.85"),
                         ("0.85", ""))
        self.assertIn("number", env_schema.validate("DIYKEY_FACE_THRESH", "high")[1])
        self.assertIn("finite", env_schema.validate("DIYKEY_FACE_THRESH", "nan")[1])
        self.assertEqual(env_schema.validate("DIYKEY_FACE_ENHANCE_SCALE", "3"), ("3", ""))
        self.assertIn("one of", env_schema.validate("DIYKEY_FACE_ENHANCE_SCALE", "9")[1])
        self.assertEqual(env_schema.validate("DIYKEY_VLM", "openai"), ("openai", ""))
        self.assertIn("one of", env_schema.validate("DIYKEY_VLM", "claude")[1])

    def test_validate_paths_urls_and_secrets(self):
        self.assertEqual(env_schema.validate("DIYKEY_RAM_MODEL", "/models/a b.onnx"),
                         ("/models/a b.onnx", ""))
        self.assertIn("safely", env_schema.validate("DIYKEY_RAM_MODEL", "/models/a#b")[1])
        self.assertEqual(env_schema.validate("DIYKEY_STT_URL", "http://127.0.0.1:8001/x"),
                         ("http://127.0.0.1:8001/x", ""))
        self.assertIn("http", env_schema.validate("DIYKEY_STT_URL", "file:///etc/passwd")[1])
        # Pictures, audio and the bearer cross the internet only over TLS.
        for url in ("http://127.0.0.1:8001/x", "http://192.168.1.5:8000/v1", "http://ovms-vlm:8000/v3",
                    "http://box.lan/v1", "http://[::1]:8000/v1", "https://api.example.com/v1"):
            self.assertEqual(env_schema.validate("DIYKEY_VLM_URL", url), (url, ""), url)
        for url in ("http://api.example.com/v1", "http://8.8.8.8/v1"):
            self.assertIn("https://", env_schema.validate("DIYKEY_VLM_URL", url)[1], url)
            self.assertIn("https://", env_schema.validate("DIYKEY_STT_URL", url)[1], url)
        for url in ("https://u:p@api.example.com/v1", "https://:p@api.example.com/v1", "http://"):
            self.assertIsNone(env_schema.validate("DIYKEY_STT_URL", url)[0], url)
        self.assertEqual(env_schema.validate("DIYKEY_STT_API_KEY", "sk-abc_123"),
                         ("sk-abc_123", ""))
        self.assertIn("token", env_schema.validate("DIYKEY_STT_API_KEY", "a b")[1])
        self.assertEqual(env_schema.validate("DIYKEY_PACKAGE_CAMERAS", "a1,b2"), ("a1,b2", ""))
        self.assertIn("comma", env_schema.validate("DIYKEY_PACKAGE_CAMERAS", "a b")[1])
        self.assertIn("unknown", env_schema.validate("DIYKEY_NOPE", "1")[1])


def _hw(igpu=False, npu=False, apple=False, openvino=False, rockchip_npu=False, rknn=True):
    return {"cpu": {"found": True, "detail": "4 cores"},
            "igpu": {"found": igpu, "detail": "no Intel GPU found (/dev/dri)"},
            "npu": {"found": npu, "detail": "no Intel NPU found (/dev/accel)"},
            "rockchip_npu": {"found": rockchip_npu, "detail": "no Rockchip NPU"},
            "rknn": rknn,
            "apple": {"found": apple, "detail": ""}, "openvino": openvino}


def _values(**extra):
    values = {key: "" for key in env_schema.SETTINGS}
    values.update(extra)
    return values


class TestFaceDevice(unittest.TestCase):
    def _with_model(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        open(os.path.join(tmp.name, env_schema.FACE_RKNN_FILE), "wb").close()
        return tmp.name

    def test_face_npu_choice_is_available_on_a_rockchip_npu(self):
        device = features.describe_device(
            "face", _values(DIYKEY_FACE_MODELS=self._with_model()), hw=_hw(rockchip_npu=True))
        self.assertEqual(device["current"], "cpu")
        npu = next(c for c in device["choices"] if c["id"] == "npu")
        self.assertTrue(npu["available"])
        self.assertEqual(npu["env"], {"DIYKEY_FACE_DEVICE": "npu"})

    def test_face_npu_choice_is_disabled_without_a_rockchip_npu(self):
        device = features.describe_device("face", _values(), hw=_hw(rockchip_npu=False))
        npu = next(c for c in device["choices"] if c["id"] == "npu")
        self.assertFalse(npu["available"])
        self.assertIn("no Rockchip NPU", npu["why"])

    def test_face_npu_choice_is_disabled_without_rknnlite(self):
        device = features.describe_device(
            "face", _values(DIYKEY_FACE_MODELS=self._with_model()),
            hw=_hw(rockchip_npu=True, rknn=False))
        npu = next(c for c in device["choices"] if c["id"] == "npu")
        self.assertFalse(npu["available"])
        self.assertIn("rknnlite", npu["why"])

    def test_face_npu_choice_requires_the_rknn_model(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        device = features.describe_device(
            "face", _values(DIYKEY_FACE_MODELS=tmp.name), hw=_hw(rockchip_npu=True))
        npu = next(c for c in device["choices"] if c["id"] == "npu")
        self.assertFalse(npu["available"])
        self.assertIn(env_schema.FACE_RKNN_FILE, npu["why"])

    def test_saved_face_npu_displays_as_cpu_when_unavailable(self):
        values = _values(DIYKEY_FACE_DEVICE="npu")
        device = features.describe_device("face", values, hw=_hw(rockchip_npu=False))
        self.assertEqual(device["current"], "cpu")


class TestUnavailableDeviceFallback(unittest.TestCase):
    def test_saved_gpu_displays_as_cpu_without_an_intel_gpu(self):
        values = _values(DIYKEY_REID_DEVICE="GPU")
        device = features.describe_device("reid", values, hw=_hw(igpu=False))
        self.assertEqual(device["current"], "cpu")

    def test_saved_openvino_gpu_displays_as_cpu_without_an_intel_gpu(self):
        values = _values(DIYKEY_ACCEL="openvino", DIYKEY_OPENVINO_DEVICE="GPU")
        device = features.describe_device("tags", values, hw=_hw(igpu=False))
        self.assertEqual(device["current"], "cpu")


class TestProblem(unittest.TestCase):
    def row(self, mid, warmup=None, exists=True, **values):
        hw = _hw(igpu=True, npu=True, openvino=True)
        rows = features.describe_modules(_values(**values), exists=lambda p: exists, hw=hw,
                                        warmup=warmup)
        row = next(r for r in rows if r["id"] == mid)
        for slot in row["model_slots"]:
            slot["kind"] = "reid" if slot["key"] == "DIYKEY_REID_MODEL" else ""
        return row

    def test_working_or_off_has_none(self):
        warm = {"re-ID": {"state": "ok", "where": "OpenVINO NPU f16"}}
        row = self.row("reid", warm, DIYKEY_REID_MODEL="/m/r.onnx", DIYKEY_REID_DEVICE="NPU")
        self.assertIsNone(features.problem(row, warm))
        self.assertIsNone(features.problem(self.row("reid", exists=False)))

    def test_missing_model_offers_an_installed_one(self):
        row = self.row("reid", exists=False, DIYKEY_REID_MODEL="/m/gone.onnx")
        items = [{"kind": "clip", "location": "built-in", "entry": "/c", "name": "c"},
                 {"kind": "reid", "location": "library", "entry": "/lib/x", "name": "x"},
                 {"kind": "reid", "location": "built-in", "entry": "/b/os", "name": "OSNet",
                  "recommended": True}]
        out = features.problem(row, items=items)
        self.assertIn("missing", out["text"])
        self.assertEqual(out["fix"], {"label": "Use OSNet",
                                      "values": {"DIYKEY_REID_MODEL": "/b/os"}})
        self.assertIsNone(features.problem(row)["fix"])

    def test_failed_load_is_plain_and_moves_to_the_cpu(self):
        for error, text in (("RuntimeError('GPU out of memory: needs 1.4 GB')",
                             "the GPU ran out of memory"),
                            ("ValueError('bad file')", "bad file")):
            warm = {"re-ID": {"state": "failed", "error": error}}
            row = self.row("reid", warm, DIYKEY_REID_MODEL="/m/r", DIYKEY_REID_DEVICE="GPU")
            out = features.problem(row, warm)
            self.assertEqual(out["text"], f"Person re-ID isn't working: {text}.")
            self.assertEqual(out["fix"]["values"], {"DIYKEY_REID_DEVICE": "CPU-OV"})

    def test_silent_fallback_is_named(self):
        warm = {"re-ID": {"state": "ok", "where": "onnxruntime CPU"}}
        row = self.row("reid", warm, DIYKEY_REID_MODEL="/m/r", DIYKEY_REID_DEVICE="NPU")
        self.assertIn("NPU couldn't run Person re-ID", features.problem(row, warm)["text"])

    def test_unreachable_server(self):
        row = self.row("vlm", DIYKEY_VLM="openai", DIYKEY_VLM_URL="http://192.0.2.5/v1")
        out = features.problem(row, servers={"vlm": {"url": "http://192.0.2.5",
                                                    "error": "timed out"}})
        self.assertIn("timed out", out["text"])


class TestDevices(unittest.TestCase):
    def test_every_device_key_is_writable(self):
        for device in env_schema.DEVICES.values():
            for key in device["keys"]:
                self.assertIn(key, env_schema.SETTINGS)
            for choice in device["choices"]:
                env = features._choice_env(device, choice)
                self.assertEqual(sorted(env), sorted(device["keys"]))
                for key, value in env.items():
                    self.assertEqual(env_schema.validate(key, value)[1], "", (key, value))

    def test_unavailable_choices_say_why(self):
        rows = {r["id"]: r for r in features.describe_modules(_values(), hw=_hw())}
        choices = {c["id"]: c for c in rows["reid"]["device"]["choices"]}
        self.assertTrue(choices["cpu"]["available"])
        self.assertEqual(choices["cpu"]["env"], {"DIYKEY_REID_DEVICE": ""})
        self.assertFalse(choices["gpu"]["available"])
        self.assertIn("/dev/dri", choices["gpu"]["why"])
        self.assertFalse(choices["npu"]["available"])
        face = {c["id"]: c for c in rows["face"]["device"]["choices"]}
        self.assertTrue(face["cpu"]["available"])
        self.assertFalse(face["npu"]["available"])
        self.assertIn("no Rockchip NPU", face["npu"]["why"])
        self.assertNotIn("device", rows["vlm"])

    def test_found_hardware_enables_choices(self):
        hw = _hw(igpu=True, npu=True, openvino=True, rockchip_npu=True)
        rows = {r["id"]: r for r in features.describe_modules(_values(), hw=hw)}
        tags = rows["tags"]["device"]["choices"]
        self.assertTrue(all(c["available"] for c in tags
                            if c["env"].get("DIYKEY_RAM_DEVICE") != "rknn"))
        rockchip = next(c for c in tags if c["env"].get("DIYKEY_RAM_DEVICE") == "rknn")
        self.assertFalse(rockchip["available"])
        self.assertIn("isn't beside", rockchip["why"])
        enhance = {c["id"]: c for c in rows["enhance"]["device"]["choices"]}
        self.assertFalse(enhance["coreml"]["available"])
        self.assertIn("Mac", enhance["coreml"]["why"])
        mac = {r["id"]: r for r in features.describe_modules(_values(), hw=_hw(apple=True))}
        self.assertTrue(all(c["available"] for c in mac["enhance"]["device"]["choices"]))

    def _default_labels(self, hw, **values):
        rows = {r["id"]: r for r in features.describe_modules(_values(**values), hw=hw)}
        return {mid: next(c for c in rows[mid]["device"]["choices"] if c["id"] == "cpu")["label"]
                for mid in ("tags", "clip", "reid", "package", "face")}

    def test_a_mac_names_where_the_default_really_runs(self):
        models = {"DIYKEY_RAM_PLUS_MODEL": "/m/ram_plus.onnx", "DIYKEY_REID_MODEL": "/m/osnet.pth"}
        self.assertEqual(self._default_labels(_hw(apple=True), **models), {
            "tags": "CPU + Core ML", "clip": "GPU", "reid": "GPU", "package": "CPU",
            "face": "CPU"})
        self.assertEqual(set(self._default_labels(_hw(), **models).values()), {"CPU"})

    def test_a_mac_says_cpu_for_models_that_stay_there(self):
        self.assertEqual(set(self._default_labels(
            _hw(apple=True), DIYKEY_RAM_PLUS_MODEL="/m/ram_plus.onnx",
            DIYKEY_RAM_PLUS_PROVIDER="cpu", DIYKEY_CLIP_MODEL="/m/clip",
            DIYKEY_REID_MODEL="/m/osnet.onnx").values()), {"CPU"})
        self.assertEqual(self._default_labels(_hw(apple=True))["tags"], "CPU")

    def test_a_mac_package_label_follows_the_setting_and_the_loaded_model(self):
        def label(where="", **extra):
            return features.describe_device(
                "package", _values(DIYKEY_PACKAGE_MODEL="/m/owl.onnx", **extra),
                _hw(apple=True), where=where)["choices"][0]["label"]
        self.assertEqual(label(), "GPU")
        self.assertEqual(label("Core ML GPU"), "GPU")
        self.assertEqual(label("onnxruntime CPU"), "CPU")
        self.assertEqual(label(DIYKEY_PACKAGE_DEVICE="CPU"), "CPU")

    def test_a_mac_label_does_not_change_what_the_choice_saves(self):
        env = {apple: next(c for c in features.describe_device(
            "clip", _values(), _hw(apple=apple))["choices"] if c["id"] == "cpu")["env"]
            for apple in (True, False)}
        self.assertEqual(env[True], env[False])

    def test_cpu_uses_openvino_where_installed(self):
        rows = {r["id"]: r for r in features.describe_modules(_values(), hw=_hw(openvino=True))}
        cpu = {mid: next(c for c in rows[mid]["device"]["choices"] if c["id"] == "cpu")["env"]
               for mid in ("tags", "reid", "clip")}
        self.assertEqual(cpu, {
            "tags": {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "CPU",
                     "DIYKEY_RAM_DEVICE": ""},
            "reid": {"DIYKEY_REID_DEVICE": "CPU-OV"}, "clip": {"DIYKEY_CLIP_DEVICE": ""}})

    def test_every_device_is_offered_or_explained(self):
        for mid, device in env_schema.DEVICES.items():
            if mid == "enhance":
                continue
            ids = {c["id"] for c in device["choices"]} | set(device.get("missing") or {})
            self.assertEqual(ids, {"cpu", "npu"} if mid == "face" else {"cpu", "gpu", "npu"}, mid)

    def test_npu_is_offered_only_where_it_works(self):
        offered = {mid for mid, device in env_schema.DEVICES.items()
                   if any(c["id"] == "npu" for c in device["choices"])}
        self.assertEqual(offered, {"tags", "reid", "package", "face"})

    def test_npu_needs_its_driver(self):
        self.addCleanup(features.hardware.cache_clear)
        for lib, found in (("libze_intel_npu.so.1", True), (None, False)):
            features.hardware.cache_clear()
            with mock.patch.object(features, "_device_nodes", return_value=["/dev/accel/accel0"]), \
                    mock.patch.object(features.importlib.util, "find_spec",
                                      return_value=object()), \
                    mock.patch.object(features.ctypes.util, "find_library", return_value=lib):
                npu = features.hardware()["npu"]
            self.assertEqual(npu["found"], found)
        self.assertIn("driver", npu["detail"])

    def test_current_choice(self):
        tags = env_schema.DEVICES["tags"]
        self.assertEqual(features._current_choice(tags, {}), "cpu")
        self.assertEqual(features._current_choice(tags, {"DIYKEY_ACCEL": "openvino"}), "gpu")
        self.assertEqual(features._current_choice(
            tags, {"DIYKEY_ACCEL": "OpenVINO", "DIYKEY_OPENVINO_DEVICE": "cpu"}), "cpu")
        self.assertEqual(features._current_choice(
            tags, {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "NPU"}), "npu")
        self.assertEqual(features._current_choice(
            tags, {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "GPU.1"}), "")
        reid = env_schema.DEVICES["reid"]
        self.assertEqual(features._current_choice(reid, {}), "cpu")
        self.assertEqual(features._current_choice(reid, {"DIYKEY_REID_DEVICE": "cpu"}), "cpu")
        self.assertEqual(features._current_choice(reid, {"DIYKEY_REID_DEVICE": "cpu-ov"}), "cpu")
        self.assertEqual(features._current_choice(reid, {"DIYKEY_REID_DEVICE": "GPU"}), "gpu")
        self.assertEqual(features._current_choice(reid, {"DIYKEY_REID_DEVICE": "MYRIAD"}), "")

    def test_core_ml_off_a_mac_is_the_cpu(self):
        enhance = env_schema.DEVICES["enhance"]
        self.assertEqual(features._effective_choice(enhance, {}, _hw()), "cpu")
        self.assertEqual(features._effective_choice(enhance, {}, _hw(apple=True)), "coreml")
        self.assertEqual(features._effective_choice(
            enhance, {"DIYKEY_FACE_ENHANCE_PROVIDER": "coreml"}, _hw(apple=True)), "coreml")
        self.assertEqual(features._effective_choice(
            enhance, {"DIYKEY_FACE_ENHANCE_PROVIDER": "mlprogram"}, _hw()), "cpu")

    def test_hardware_reads_intel_nodes_only(self):
        vendors = {"/sys/class/drm/renderD128/device/vendor": "0x10de\n",
                   "/sys/class/drm/renderD129/device/vendor": "0x8086\n"}

        def fake_glob(pattern):
            if pattern.startswith("/dev/dri"):
                return ["/dev/dri/renderD128", "/dev/dri/renderD129"]
            return []

        def fake_open(path, *a, **k):
            if path in vendors:
                return mock.mock_open(read_data=vendors[path])()
            raise OSError(path)

        features.hardware.cache_clear()
        self.addCleanup(features.hardware.cache_clear)
        with mock.patch.object(features.glob, "glob", fake_glob), \
                mock.patch("builtins.open", fake_open), \
                mock.patch.object(features.importlib.util, "find_spec", return_value=object()), \
                mock.patch.object(features.sys, "platform", "linux"):
            hw = features.hardware()
        self.assertTrue(hw["igpu"]["found"])
        self.assertFalse(hw["npu"]["found"])
        self.assertTrue(hw["openvino"])
        features.hardware.cache_clear()
        with mock.patch.object(features.glob, "glob", fake_glob), \
                mock.patch("builtins.open", fake_open), \
                mock.patch.object(features.importlib.util, "find_spec", return_value=None), \
                mock.patch.object(features.sys, "platform", "linux"):
            hw = features.hardware()
        self.assertFalse(hw["igpu"]["found"])
        self.assertIn("OpenVINO", hw["igpu"]["detail"])


class TestPreview(unittest.TestCase):
    def test_no_edits_no_lines(self):
        out = features.preview(_values(), {}, hw=_hw())
        self.assertEqual(out, {"lines": [], "effects": [], "errors": []})
        out = features.preview(_values(DIYKEY_FACE_MIN_PX="40"), {"DIYKEY_FACE_MIN_PX": "040"},
                              hw=_hw())
        self.assertEqual(out["lines"], [])

    def test_lines_are_what_the_writer_writes(self):
        out = features.preview(_values(DIYKEY_LPR_MIN_PX="60"), {
            "DIYKEY_FACE": "off", "DIYKEY_FACE_THRESH": "0.850",
            "DIYKEY_LPR_MIN_PX": "", "DIYKEY_STT_API_KEY": "sk-1"}, hw=_hw())
        self.assertEqual(out["lines"], [
            {"key": "DIYKEY_FACE", "value": "0", "secret": False},
            {"key": "DIYKEY_FACE_THRESH", "value": "0.85", "secret": False},
            {"key": "DIYKEY_LPR_MIN_PX", "value": None, "secret": False},
            {"key": "DIYKEY_STT_API_KEY", "value": "sk-1", "secret": True},
        ])
        self.assertIn("restarts", out["effects"][0])

    def test_a_secret_is_not_compared_with_the_stored_one(self):
        out = features.preview(_values(DIYKEY_VLM_API_KEY="sk-1"), {"DIYKEY_VLM_API_KEY": "sk-1"},
                              hw=_hw())
        self.assertEqual(out["lines"], [{"key": "DIYKEY_VLM_API_KEY", "value": "sk-1",
                                         "secret": True}])

    def test_invalid_values_are_errors_not_lines(self):
        out = features.preview(_values(), {"DIYKEY_FACE_MIN_PX": "big", "DIYKEY_NOPE": "1"},
                              hw=_hw())
        self.assertEqual(out["lines"], [])
        self.assertEqual(len(out["errors"]), 2)

    def test_module_off_says_what_protect_loses(self):
        out = features.preview(_values(DIYKEY_RAM_MODEL="/m/d.onnx"),
                              {"DIYKEY_RAM_MODEL": "0", "DIYKEY_FACE": "0"}, hw=_hw())
        fx = out["effects"]
        self.assertIn("Turns off Faces.", fx)
        self.assertIn("Protect stops offering face recognition.", fx)
        self.assertIn("Protect stops offering object tags.", fx)

    def test_person_and_deep_mode_notes(self):
        out = features.preview(_values(DIYKEY_VLM="mlx"),
                              {"DIYKEY_PERSON_REID": "0", "DIYKEY_DEEP_MODE": "1"}, hw=_hw())
        fx = " ".join(out["effects"])
        self.assertIn("Protect stops offering person re-identification.", fx)
        self.assertIn("Protect starts offering Deep Understanding.", fx)
        self.assertIn("stops asking this key for tags", fx)

    def test_device_change(self):
        hw = _hw(igpu=True, openvino=True)
        out = features.preview(_values(), {"DIYKEY_ACCEL": "openvino",
                                          "DIYKEY_OPENVINO_DEVICE": "GPU"}, hw=hw)
        self.assertIn("Loads Object tags on GPU when the key starts.", out["effects"])
        self.assertNotIn("New settings", " ".join(out["effects"]))
        out = features.preview(_values(DIYKEY_REID_DEVICE="CPU"), {"DIYKEY_REID_DEVICE": ""},
                              hw=hw)
        self.assertEqual([line["key"] for line in out["lines"]], ["DIYKEY_REID_DEVICE"])
        self.assertNotIn("Loads", " ".join(out["effects"]))

    def test_speech_and_session_search_warnings(self):
        out = features.preview(_values(), {"DIYKEY_STT": "openai",
                                          "DIYKEY_E5_MODEL": "/m/e5"}, hw=_hw())
        fx = " ".join(out["effects"])
        self.assertIn("stays off until a transcription URL", fx)
        self.assertNotIn("Turns on Speech to text", fx)
        self.assertIn("only work together", fx)
        out = features.preview(_values(DIYKEY_STT="openai"),
                              {"DIYKEY_STT_URL": "http://127.0.0.1:8001/v1/audio"}, hw=_hw())
        self.assertIn("Protect starts offering speech to text.", out["effects"])
        out = features.preview(_values(), {"DIYKEY_STT": "mlx"}, hw=_hw())
        self.assertIn("Protect starts offering speech to text.", out["effects"])

    def test_settings_and_key_settings(self):
        out = features.preview(_values(), {"DIYKEY_FACE_MIN_PX": "64",
                                          "DIYKEY_TASK_WORKERS": "2"}, hw=_hw())
        self.assertIn("New settings for Faces.", out["effects"])
        self.assertIn("New key settings.", out["effects"])


class TestConsoleFields(unittest.TestCase):
    def test_pending_rows_name_the_feature_and_label(self):
        rows = env_schema.pending_rows(["DIYKEY_FACE_MIN_PX", "DIYKEY_TASK_WORKERS",
                                     "DIYKEY_ACCEL", "DIYKEY_LPR", "DIYKEY_RAM_MODEL",
                                     "DIYKEY_NOT_A_SETTING"])
        self.assertEqual(rows, [
            {"key": "DIYKEY_FACE_MIN_PX", "feature": "face", "label": "Smallest face"},
            {"key": "DIYKEY_TASK_WORKERS", "feature": "system", "label": "Task workers"},
            {"key": "DIYKEY_ACCEL", "feature": "tags", "label": "Accelerator"},
            {"key": "DIYKEY_LPR", "feature": "lpr", "label": "Licence plates"},
            {"key": "DIYKEY_RAM_MODEL", "feature": "tags", "label": "Detector"},
            {"key": "DIYKEY_NOT_A_SETTING", "feature": "", "label": "DIYKEY_NOT_A_SETTING"},
        ])

    def test_every_setting_has_a_feature(self):
        for key in env_schema.SETTINGS:
            self.assertIn(key, env_schema.FEATURE_OF)

    def test_model_slots(self):
        values = {"DIYKEY_RAM_MODEL": "/models/yolo.onnx", "DIYKEY_VLM_MODEL": "qwen"}
        slots = {m["id"]: features.model_slots(m, values) for m in env_schema.MODULES}
        self.assertEqual(slots["tags"][0], {"key": "DIYKEY_RAM_MODEL", "kind": "",
                                            "label": "Detector",
                                            "value": "/models/yolo.onnx"})
        self.assertEqual([s["key"] for s in slots["tags"]],
                         ["DIYKEY_RAM_MODEL", "DIYKEY_RAM_PLUS_MODEL", "DIYKEY_RAM_TAGS"])
        self.assertEqual([s["key"] for s in slots["lpr"]],
                         ["DIYKEY_LPR_OCR_MODEL", "DIYKEY_LPR_DETECTOR_MODEL"])
        self.assertEqual(slots["vlm"][0]["value"], "qwen")
        for module in env_schema.MODULES:
            if module["enable"].get("kind") == "path":
                self.assertEqual(slots[module["id"]][0]["key"], module["enable"]["key"])

    def test_first_line(self):
        self.assertEqual(features.first_line("RuntimeError('OCR model not found\\nTraceback')"),
                         "RuntimeError('OCR model not found")
        self.assertEqual(features.first_line("one\ntwo"), "one")
        self.assertEqual(features.first_line(None), "")
        self.assertEqual(len(features.first_line("x" * 500)), 200)

    def test_fail_reason(self):
        lpr = env_schema.MODULE_BY_ID["lpr"]
        warmup = {"LPR": {"state": "failed", "error": "OSError('not found: cct')\nmore"}}
        self.assertEqual(features.fail_reason(lpr, warmup), "OSError('not found: cct')")
        self.assertEqual(features.fail_reason(lpr, {"LPR": {"state": "ok"}}), "")
        self.assertEqual(features.fail_reason(lpr, None), "")
        tags = env_schema.MODULE_BY_ID["tags"]
        self.assertEqual(features.fail_reason(tags, {"RAM++": {"state": "failed"}}),
                         "RAM++ failed to load")

    def test_flag_value(self):
        flags = {"a": {"enabled": True, "version": "v1"}, "b": False, "c": "yes"}
        self.assertTrue(features.flag_value(flags, "a"))
        self.assertFalse(features.flag_value(flags, "b"))
        self.assertIsNone(features.flag_value(flags, "c"))
        self.assertIsNone(features.flag_value(flags, "missing"))
        self.assertIsNone(features.flag_value(None, "a"))

    def test_modules_carry_reason_flag_and_slots(self):
        sent = {"supportLicensePlateRecognition": {"enabled": True}}
        rows = {row["id"]: row for row in features.describe_modules(
            {"DIYKEY_LPR": "1"}, lambda _: True, hw=_hw(),
            warmup={"LPR": {"state": "failed", "error": "boom"}}, sent_flags=sent,
            now_flags={"supportLicensePlateRecognition": False})}
        lpr = rows["lpr"]
        self.assertEqual(lpr["fail_reason"], "boom")
        self.assertEqual(lpr["protect_flag"], {"name": "supportLicensePlateRecognition",
                                               "sent": True, "now": False})
        self.assertEqual(lpr["model_slots"][0]["key"], "DIYKEY_LPR_OCR_MODEL")
        self.assertIsNone(rows["package"]["protect_flag"])
        self.assertEqual([f["name"] for f in rows["reid"]["protect_flags"]], ["supportPersonReId"])
        self.assertEqual(rows["face"]["fail_reason"], "")
        self.assertIsNone(rows["face"]["protect_flag"]["sent"])

    def test_flags_and_warmup_names_match_the_core(self):
        for module in env_schema.MODULES:
            for flag in module["flags"]:
                self.assertIn(flag, env_schema.FLAG_LABELS, module["id"])
        with open(os.path.join(_ROOT, "ai", "handlers", "warmup.py"), encoding="utf-8") as f:
            source = f.read()
        for module in env_schema.MODULES:
            for name in module["warmup"]:
                self.assertRegex(source, r'_warm_(one|result)\("' + re.escape(name) + '"',
                                 (module["id"], name))


class TestAdvertisedMatchesTheKey(unittest.TestCase):
    """advertised() restates feature_flags._feature_flags; this catches the two drifting."""

    def setUp(self):
        try:
            from diykey.protocol.ucp4 import client  # noqa: F401 - skip without the key's dependencies
        except Exception as e:  # noqa: BLE001 - the key's dependencies are optional here
            self.skipTest(f"ucp4_client not importable: {e!r}")
        self.flags = feature_flags._feature_flags

    def test_cases(self):
        cases = [
            {},
            {"DIYKEY_RAM_MODEL": "0", "DIYKEY_FACE": "off", "DIYKEY_CLIP": "0"},
            {"DIYKEY_VLM": "openai", "DIYKEY_DEEP_MODE": "1", "DIYKEY_PERSON_REID": "no"},
            {"DIYKEY_VLM": "off", "DIYKEY_STT": "openai"},
            {"DIYKEY_STT": "openai", "DIYKEY_STT_URL": "http://127.0.0.1:8001/v1",
             "DIYKEY_LPR": "0", "DIYKEY_FACE_ENHANCE": "0"},
        ]
        for env in cases:
            sent = self.flags(dict(env))
            mine = features.advertised(env)
            for flag, value in mine.items():
                got = sent[flag]
                got = got.get("enabled") if isinstance(got, dict) else got
                self.assertEqual(value, bool(got), (env, flag))

    def test_exact_reads_the_environment_like_the_core(self):
        cases = [
            {},
            {"DIYKEY_FACE": "", "DIYKEY_RAM_MODEL": "", "DIYKEY_LPR": " "},
            {"DIYKEY_VLM": ""},
            {"DIYKEY_VLM": "mlx", "DIYKEY_DEEP_MODE": "maybe"},
            {"DIYKEY_VLM": "openai", "DIYKEY_DEEP_MODE": "on", "DIYKEY_CLIP": "no"},
            {"DIYKEY_STT": "openai", "DIYKEY_STT_URL": "https://192.0.2.9/v1",
             "DIYKEY_PERSON_REID": "", "DIYKEY_FACE_ENHANCE": "false"},
        ]
        for env in cases:
            sent = self.flags(dict(env))
            mine = features.advertised(env, exact=True)
            for flag, value in mine.items():
                got = sent[flag]
                got = got.get("enabled") if isinstance(got, dict) else got
                self.assertEqual(value, bool(got), (env, flag))

class TestSettingsReference(unittest.TestCase):
    """core/env_reference.py lists every setting the code reads, and the examples and
    docs/reference/settings.md generated from it are current."""

    def _read_names(self):
        names = set()
        for root, dirs, files in os.walk(_ROOT):
            dirs[:] = [d for d in dirs if d not in ("tests", "__pycache__")]
            for name in files:
                path = os.path.join(root, name)
                if name.endswith((".py", ".sh")) and not path.endswith(os.path.join("core", "env_reference.py")):
                    with open(path, encoding="utf-8") as f:
                        names |= set(re.findall(r"\bDIYKEY_[A-Z0-9_]*[A-Z0-9]\b", f.read()))
        return names

    def test_every_setting_the_code_reads_is_listed(self):
        from diykey.core import env_reference as ref
        known = set(ref.KEYS) | set(ref.INTERNAL) | set(ref.COMPOSE)
        missing = sorted(n for n in self._read_names()
                         if n not in known and not n.startswith(ref.SCENE_PREFIX))
        self.assertEqual(missing, [], "add these to diykey/core/env_reference.py")
        self.assertEqual(sorted(set(env_schema.SETTINGS) - set(ref.KEYS)), [])

    def test_generated_files_are_current(self):
        repo = os.path.dirname(_ROOT)
        tool = os.path.join(repo, "tools", "gen_env_examples.py")
        if not os.path.exists(tool) or not os.path.isdir(os.path.join(repo, "deploy")):
            self.skipTest("tools/ and deploy/ not in this checkout")
        out = subprocess.run([sys.executable, tool, "--check"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, "run python3 tools/gen_env_examples.py: " + out.stdout)


if __name__ == "__main__":
    unittest.main()
