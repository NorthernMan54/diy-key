# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the settings mean for each feature: whether it is on and its model is there, where it
runs, what problem it has, which getInfo flags it makes the key send, and what a change would
do. The settings themselves are in env_schema.py; this is the logic the web console and the
orchestrator build on."""
import ctypes.util
import functools
import glob
import importlib.util
import os
import re
import sys
from diykey.core import config
from diykey.core import env_schema


def model_slots(module, values):
    """The settings of a feature that name a model. `kind` is the model kind its picker
    lists; the model library fills it in."""
    specs = []
    if module["enable"].get("kind") == "path":
        specs.append(env_schema.SETTINGS[module["enable"]["key"]])
    specs += [spec for spec in module["settings"] if spec["model"]]
    return [{"key": spec["key"], "kind": "", "label": spec["label"],
             "value": str(values.get(spec["key"]) or "")} for spec in specs]


def first_line(text, limit=200):
    """The first line of an error. The core stores repr(exception), where a newline in the
    message is the two characters backslash and n."""
    text = str(text or "").replace("\\n", "\n").strip()
    return text.splitlines()[0].strip()[:limit] if text else ""


def fail_reason(module, warmup):
    """First line of the first failed start-up load of this feature, or ""."""
    if not isinstance(warmup, dict):
        return ""
    for name in module["warmup"]:
        entry = warmup.get(name)
        if isinstance(entry, dict) and entry.get("state") == "failed":
            return first_line(entry.get("error")) or f"{name} failed to load"
    return ""


def flag_value(flags, name):
    """A getInfo flag as sent: {"enabled": bool} or a plain bool. None when absent."""
    if not isinstance(flags, dict):
        return None
    value = flags.get(name)
    if isinstance(value, dict):
        value = value.get("enabled")
    return value if isinstance(value, bool) else None


def _enable(module, values):
    control = module["enable"]
    kind = control.get("kind")
    key = control.get("key")
    if control["control"] == "none":
        return True
    value = values.get(key)
    if kind == "flag":
        # Flags are on unless explicitly off, matching ucp4_client._enabled.
        return not env_schema.is_off(value)
    if kind == "path":
        return env_schema.path_set(value)
    if kind == "backend":
        choices = control.get("choices") or []
        return str(value or "").strip() in choices and not env_schema.is_off(value)
    return bool(value)


def _local_path(value):
    """True for a value that names a local path rather than a model or repo name, which the
    loader fetches itself (an MLX repo is "owner/name", so a slash alone is not enough)."""
    return value.startswith(("/", "~", "./", "../")) or value.lower().endswith(".onnx")


def _model_at(values, key, exists, expand=False):
    """(ready, detail) for a setting that must name an existing file or folder. `expand`
    only where the loader itself expands ~, or a path it cannot open would look ready."""
    raw = str(values.get(key) or "").strip()
    if not raw:
        return False, f"{key} is not set"
    if env_schema.is_off(raw):
        return False, f"{key} is off"
    path = os.path.expanduser(raw) if expand else raw
    if not exists(path):
        return False, f"not found: {path}"
    return True, ""


def _ready(module, values, exists):
    """(ready, detail): whether the model the feature loads is there. Path checks only; a
    file that exists can still fail to load in the core."""
    mid = module["id"]
    if mid == "tags":
        return _model_at(values, "DIYKEY_RAM_MODEL", exists)
    if mid in ("reid", "package", "e5", "rerank"):
        return _model_at(values, module["enable"]["key"], exists, expand=True)
    if mid == "enhance":
        return _model_at(values, "DIYKEY_FACE_ENHANCE_MODEL", exists)
    if mid == "face":
        raw = str(values.get("DIYKEY_FACE_MODELS") or "").strip()
        if env_schema.is_off(raw) and raw:
            return False, "DIYKEY_FACE_MODELS is off"
        folder = raw or env_schema.FACE_DIR_DEFAULT
        missing = [name for name in env_schema.FACE_FILES if not exists(os.path.join(folder, name))]
        if missing:
            return False, f"not found in {folder}: {', '.join(missing)}"
        return True, ""
    if mid == "lpr":
        raw = str(values.get("DIYKEY_LPR_OCR_MODEL") or "").strip()
        if raw and _local_path(raw):
            return _model_at(values, "DIYKEY_LPR_OCR_MODEL", exists, expand=True)
        return True, ""
    if mid == "vlm":
        backend = str(values.get("DIYKEY_VLM") or "").strip()
        if backend == "openai":
            if str(values.get("DIYKEY_VLM_URL") or "").strip():
                return True, ""
            return False, "DIYKEY_VLM_URL is not set"
        if backend in ("mlx", "transformers"):
            raw = str(values.get("DIYKEY_VLM_MODEL") or "").strip()
            if raw and _local_path(raw):
                return _model_at(values, "DIYKEY_VLM_MODEL", exists)
            return (True, "") if raw else (False, "DIYKEY_VLM_MODEL is not set")
        if backend == "cloud":
            return True, ""
        return False, "DIYKEY_VLM is off"
    if mid == "stt":
        if str(values.get("DIYKEY_STT") or "").strip().lower() == "mlx":
            raw = str(values.get("DIYKEY_STT_MODEL") or "").strip()
            if _local_path(raw):
                return _model_at(values, "DIYKEY_STT_MODEL", exists, expand=True)
            return True, ""
        if str(values.get("DIYKEY_STT_URL") or "").strip():
            return True, ""
        return False, "DIYKEY_STT_URL is not set"
    # CLIP falls back to open_clip when its OpenVINO folder is missing.
    return True, ""


def _device_nodes(pattern, sysfs_class, vendor, sysfs_root="/sys"):
    """Device nodes matching pattern whose PCI vendor is `vendor`. A node whose vendor
    can't be read counts only when the class tree itself is absent, as in a container that
    passed the device through without /sys."""
    class_dir = os.path.join(sysfs_root, "class", sysfs_class)
    class_present = os.path.isdir(class_dir)
    found = []
    for node in sorted(glob.glob(pattern)):
        path = os.path.join(sysfs_root, "class", sysfs_class, os.path.basename(node), "device",
                            "vendor")
        try:
            with open(path) as f:
                seen = f.read().strip().lower()
        except OSError:
            seen = ""
        if seen == vendor or (seen == "" and not class_present):
            found.append(node)
    return found


def _rockchip_npu(sysfs_root="/sys"):
    """True when a DRM render node reports a Rockchip NPU, or the RKNPU debug node exists."""
    pattern = os.path.join(sysfs_root, "class", "drm", "renderD*", "device", "of_node",
                           "compatible")
    for path in glob.glob(pattern):
        try:
            with open(path) as f:
                text = f.read().lower()
        except OSError:
            continue
        if "rockchip" in text and "npu" in text:
            return True
    return os.path.exists(os.path.join(sysfs_root, "kernel", "debug", "rknpu", "load"))


@functools.lru_cache(maxsize=1)
def hardware():
    """The devices the device choices depend on, as this process sees them. The web UI
    runs beside the key core (run_all.py), so it sees the same devices and packages."""
    openvino = importlib.util.find_spec("openvino") is not None
    apple = sys.platform == "darwin"
    intel = "0x8086"
    render_nodes = glob.glob("/dev/dri/renderD*")
    gpu_nodes = _device_nodes("/dev/dri/renderD*", "drm", intel)
    npu_nodes = _device_nodes("/dev/accel/accel*", "accel", intel)
    rockchip_npu = _rockchip_npu()
    rknn = importlib.util.find_spec("rknnlite") is not None
    if gpu_nodes and openvino:
        igpu = {"found": True, "detail": "Intel GPU through OpenVINO"}
    elif gpu_nodes:
        igpu = {"found": False, "detail": "an Intel GPU is here, but OpenVINO isn't "
                                          "installed"}
    elif render_nodes:
        igpu = {"found": False, "detail": "a graphics device is here, but it is not an Intel GPU"}
    elif apple:
        igpu = {"found": False, "detail": "OpenVINO's GPU is an Intel GPU; Core ML and "
                                          "PyTorch use the Apple GPU themselves"}
    else:
        igpu = {"found": False, "detail": "no Intel GPU found (/dev/dri)"}
    if npu_nodes and openvino and ctypes.util.find_library("ze_intel_npu"):
        npu = {"found": True, "detail": "Intel NPU through OpenVINO"}
    elif npu_nodes and openvino:
        npu = {"found": False, "detail": "an NPU is here, but Intel's NPU driver "
                                         "(libze_intel_npu) isn't installed"}
    elif npu_nodes:
        npu = {"found": False, "detail": "an NPU is here, but OpenVINO isn't installed"}
    elif rockchip_npu:
        npu = {"found": False, "detail": "a Rockchip NPU is here; Faces can use it through "
                                          "RKNN, but the other models use Intel NPU through "
                                          "OpenVINO"}
    elif apple:
        npu = {"found": False, "detail": "the Neural Engine is reached through Core ML only"}
    else:
        npu = {"found": False, "detail": "no Intel NPU found (/dev/accel)"}
    return {
        "cpu": {"found": True, "detail": f"{os.cpu_count() or '?'} cores"},
        "igpu": igpu,
        "npu": npu,
        "rockchip_npu": {"found": rockchip_npu,
                         "detail": "Rockchip NPU via RKNN" if rockchip_npu else "no Rockchip NPU"},
        "rknn": rknn,
        "apple": {"found": apple,
                  "detail": "Core ML: Apple GPU and Neural Engine" if apple else "not a Mac"},
        "openvino": openvino,
    }


def _available(needs, hw):
    """(usable, why not) for a choice's requirement."""
    if not needs:
        return True, ""
    if needs in ("igpu", "npu"):
        return bool(hw[needs]["found"]), "" if hw[needs]["found"] else hw[needs]["detail"]
    if needs == "rockchip_npu":
        found = hw.get("rockchip_npu", {})
        if not found.get("found"):
            return False, found.get("detail", "no Rockchip NPU found")
        if not hw.get("rknn"):
            return False, "a Rockchip NPU is here, but rknnlite isn't installed"
        return True, ""
    if needs == "apple":
        return bool(hw["apple"]["found"]), "" if hw["apple"]["found"] else \
            "Core ML runs on a Mac only"
    if needs == "openvino":
        return bool(hw["openvino"]), "" if hw["openvino"] else "OpenVINO isn't installed here"
    return False, needs


def _choice_env(device, choice, openvino=False):
    """{key: value} that selects `choice`; "" clears the key."""
    faster = choice.get("openvino") if openvino else None
    if device["kind"] == "key":
        return {device["key"]: faster or choice["value"]}
    return dict(faster or choice["env"])


def _current_choice(device, values):
    """The choice id the settings select now, or "" for a value no choice describes."""
    if device["kind"] == "accel":
        if str(values.get("DIYKEY_RAM_DEVICE") or "").strip().lower() in (
                "rknn", "npu", "rockchip"):
            return "npu"
        if str(values.get("DIYKEY_ACCEL") or "").strip().lower() != "openvino":
            return "cpu"
        ov = str(values.get("DIYKEY_OPENVINO_DEVICE") or "").strip().upper()
        # ov_session.py defaults DIYKEY_OPENVINO_DEVICE to GPU.
        return {"": "gpu", "GPU": "gpu", "CPU": "cpu", "NPU": "npu"}.get(ov, "")
    value = str(values.get(device["key"]) or "").strip()
    for choice in device["choices"]:
        if value.upper() in (choice["value"].upper(), choice.get("openvino")):
            return choice["id"]
    # Aliases the loaders accept: CPU is onnxruntime (or OpenVINO's CPU for CLIP, its
    # default), and coreml is face_enhance's default.
    if value.upper() == "CPU":
        return "cpu"
    if device["key"] == "DIYKEY_FACE_ENHANCE_PROVIDER" and value.lower() == "coreml":
        return "coreml"
    return ""


def _effective_choice(device, values, hw):
    """_current_choice, except that Core ML off a Mac is the CPU: face_enhance keeps only
    the providers onnxruntime has. A saved choice this host cannot run also displays as CPU,
    because the model loaders fall back to the CPU."""
    choice = _current_choice(device, values)
    if device["keys"] == ["DIYKEY_FACE_ENHANCE_PROVIDER"] and \
            choice in ("coreml", "mlprogram") and not hw["apple"]["found"]:
        return "cpu"
    chosen = next((c for c in device["choices"] if c["id"] == choice), None)
    if chosen is not None:
        same = [c for c in device["choices"] if c["id"] == choice]
        if not any(_available(c.get("needs"), hw)[0] for c in same):
            return "cpu"
    return choice


def _mac_default(module_id, values, where=""):
    """(label, detail) of where a module's default choice runs on a Mac, or None for the CPU.
    The loaders pick the Apple GPU or Core ML themselves, so no setting says it. `where` is what
    the loaded model reported, if it has."""
    def path(key):
        raw = str(values.get(key) or "").strip()
        return "" if raw.lower() in ("0", "off") else raw

    if module_id == "clip" and not path("DIYKEY_CLIP_MODEL"):
        return "GPU", "the Apple GPU, through PyTorch"
    if module_id == "reid" and path("DIYKEY_REID_MODEL") and \
            not path("DIYKEY_REID_MODEL").lower().endswith(".onnx"):
        return "GPU", "the Apple GPU, through PyTorch"
    if module_id == "package" and path("DIYKEY_PACKAGE_MODEL") and \
            not str(values.get("DIYKEY_PACKAGE_DEVICE") or "").strip() and "CPU" not in where:
        return "GPU", "the Apple GPU, through Core ML"
    if module_id == "tags" and path("DIYKEY_RAM_PLUS_MODEL") and \
            str(values.get("DIYKEY_RAM_PLUS_PROVIDER") or "coreml").strip().lower() == "coreml":
        return "CPU + Core ML", "the detector on the CPU, RAM++ through Core ML"
    return None


def describe_device(module_id, values, hw=None, where=""):
    """A module's device picker: the choices, which this host can run, and the current one.
    None for a module whose device is not a setting."""
    device = env_schema.DEVICES.get(module_id)
    if device is None:
        return None
    hw = hardware() if hw is None else hw
    choices = []
    for choice in device["choices"]:
        ok, why = _available(choice.get("needs"), hw)
        choices.append({"id": choice["id"], "label": choice["label"],
                        "detail": choice["detail"],
                        "env": _choice_env(device, choice, hw["openvino"]),
                        "available": ok, "why": why,
                        "needs": choice.get("needs") or ""})
    mac = _mac_default(module_id, values, where) if hw["apple"]["found"] else None
    if mac:
        # The id stays "cpu": it names the setting's default, which the page saves and compares.
        for choice in choices:
            if choice["id"] == "cpu":
                choice["label"], choice["detail"] = mac
    if module_id == "face":
        folder = str(values.get("DIYKEY_FACE_MODELS") or env_schema.FACE_DIR_DEFAULT)
        if not os.path.exists(os.path.join(folder, env_schema.FACE_RKNN_FILE)):
            for choice in choices:
                if choice["id"] == "npu" and choice["available"]:
                    choice["available"] = False
                    choice["why"] = (f"{env_schema.FACE_RKNN_FILE} isn't in "
                                     "DIYKEY_FACE_MODELS")
    if module_id == "tags":
        key = "DIYKEY_RAM_MODEL"
        raw = str(values.get(key) or "").strip()
        rknn = os.path.splitext(os.path.expanduser(raw))[0] + ".rknn" if raw else ""
        for choice in choices:
            if choice.get("needs") != "rockchip_npu" or not choice["available"]:
                continue
            if not rknn or not os.path.exists(rknn):
                choice["available"] = False
                choice["why"] = f"{os.path.basename(rknn) if rknn else 'the .rknn model'} " \
                                f"isn't beside {key}"
    current = _effective_choice(device, values, hw)
    if current != "cpu" and not any(c["id"] == current and c["available"] for c in choices):
        if any(c["id"] == "cpu" and c["available"] for c in choices):
            current = "cpu"
    return {
        "keys": list(device["keys"]),
        "current": current,
        "values": {k: str(values.get(k) or "") for k in device["keys"]},
        "choices": choices,
        "note": device.get("note", ""),
        "missing": dict(device.get("missing") or {}),
    }


_EXCEPTION = re.compile(r"^[A-Za-z_.]+\((['\"])(.*)\1,?\)$")


def plain_reason(reason):
    """A warm-up error without Python's wrapping."""
    match = _EXCEPTION.match(reason or "")
    return (match.group(2) if match else reason or "").strip().rstrip(".")


def problem(row, warmup=None, items=(), servers=None):
    """What stops a feature from working as set, in the user's words, with the settings that fix
    it: {"text", "fix": {"label", "values"} or None}. None when all is well. `row` is a
    describe_modules row, `items` and `servers` the model library's."""
    if not row["on"]:
        return None
    name, device = row["name"], row.get("device") or {}
    chosen = device.get("current")
    cpu = next((c for c in device.get("choices") or [] if c["id"] == "cpu" and c["available"]),
               None)
    to_cpu = {"label": "Run it on the CPU", "values": cpu["env"]} if cpu and \
        chosen in ("gpu", "npu") else None
    if not row["ready"] and row["ready_detail"].startswith("not found"):
        slot = next((s for s in row["model_slots"] if s.get("kind")), None)
        spare = [i for i in items if slot and i.get("kind") == slot["kind"]
                 and i.get("location") != "server" and i.get("entry")
                 and not i.get("check_error")]
        spare.sort(key=lambda i: (not i.get("recommended"), i["location"] != "built-in"))
        fix = {"label": f"Use {spare[0]['name']}",
               "values": {slot["key"]: spare[0]["entry"]}} if spare else None
        return {"text": f"{name} isn't working: its model file is missing.", "fix": fix}
    if row["fail_reason"]:
        reason = plain_reason(row["fail_reason"])
        if "memory" in reason.lower() and to_cpu:
            reason = f"the {chosen.upper()} ran out of memory"
        return {"text": f"{name} isn't working: {reason}.", "fix": to_cpu}
    server = (servers or {}).get(row["id"]) or {}
    if server.get("url") and server.get("error"):
        return {"text": f"{name} isn't working: its server doesn't answer ({server['error']}).",
                "fix": None}
    if to_cpu:
        for load in row.get("warmup") or []:
            where = str(((warmup or {}).get(load) or {}).get("where") or "")
            if where and chosen.upper() not in where.upper():
                # It still works, so this is a note, not a fix: "runs_on" is where it really runs.
                return {"text": f"The {chosen.upper()} couldn't run {name}, so it's on the CPU.",
                        "fix": {"label": "Keep it on the CPU", "values": cpu["env"]},
                        "level": "warn", "runs_on": "cpu"}
    return None


def advertised(values, exact=False):
    """The getInfo flags these settings make the key send, by ucp4_client._feature_flags'
    rules. By default an empty value counts as unset: the catalog's values can't tell them
    apart. With `exact`, `values` is the key's real environment, read as the core reads it:
    a key that is present but blank is off, and an absent DIYKEY_VLM still offers AI Summary.
    """
    def on(key):
        if exact:
            return not config.switched_off(values.get(key))
        return not env_schema.is_off(values.get(key))

    def text(key):
        return str(values.get(key) or "").strip()

    vlm_value = text("DIYKEY_VLM").lower()
    vlm = vlm_value in ("mlx", "transformers", "openai", "cloud")
    ram = on("DIYKEY_RAM_MODEL")
    if exact:
        summary = "DIYKEY_VLM" not in values or vlm
        deep = text("DIYKEY_DEEP_MODE").lower() in ("1", "true", "yes", "on")
    else:
        summary = vlm_value == "" or vlm
        deep = env_schema.as_bool(values.get("DIYKEY_DEEP_MODE"), False)
    return {
        "supportRecognizeAnything": ram,
        "supportRetroactiveProcessing": ram,
        "supportPersonReId": on("DIYKEY_PERSON_REID"),
        "supportImageSearch": on("DIYKEY_CLIP"),
        "supportFaceRecognition": on("DIYKEY_FACE"),
        "supportFaceEnhancement": on("DIYKEY_FACE_ENHANCE"),
        "supportLicensePlateRecognition": on("DIYKEY_LPR"),
        "supportAiSummary": summary,
        "supportStt": text("DIYKEY_STT").lower() == "mlx" or
        text("DIYKEY_STT").lower() == "openai" and
        text("DIYKEY_STT_URL").lower().startswith(("http://", "https://")),
        "supportDeepMode": vlm and deep,
    }


def _module_states(values):
    return {module["id"]: _enable(module, values) for module in env_schema.MODULES}


def preview(values, edits, hw=None):
    """What saving `edits` over the current `values` would do, before it is saved.

    Returns {"lines": [{"key", "value", "secret"}], "effects": [str], "errors": [str]}:
    one line per key the save would change (value None removes the line, as envfile.write
    does), and what follows from it in plain words.
    """
    hw = hardware() if hw is None else hw
    after = dict(values)
    lines, errors = [], []
    for key, raw in (edits or {}).items():
        clean, error = env_schema.validate(key, raw)
        if error:
            errors.append(error)
            continue
        current, bad = env_schema.validate(key, values.get(key))
        # A secret is never compared with the stored one: that would tell a caller
        # without the access token whether a guess is right.
        if not env_schema.SETTINGS[key]["secret"] and \
                clean == (str(values.get(key) or "").strip() if bad else current):
            continue
        after[key] = clean
        lines.append({"key": key, "value": clean if clean != "" else None,
                      "secret": bool(env_schema.SETTINGS[key]["secret"])})
    lines.sort(key=lambda line: line["key"])
    effects = []
    if not lines:
        return {"lines": lines, "effects": effects, "errors": errors}
    effects.append("Nothing changes until the key restarts: it reads diykey.env when it "
                   "starts.")
    changed = {line["key"] for line in lines}
    flags_before, flags_after = advertised(values), advertised(after)
    before_on, after_on = _module_states(values), _module_states(after)
    # Speech to text runs only with a URL, which the module switch alone doesn't show.
    before_on["stt"], after_on["stt"] = flags_before["supportStt"], flags_after["supportStt"]
    for module in env_schema.MODULES:
        mid = module["id"]
        if before_on[mid] == after_on[mid]:
            continue
        verb = "on" if after_on[mid] else "off"
        effects.append(f"Turns {verb} {module['name']}.")
    for flag, label in env_schema.FLAG_LABELS.items():
        if flags_before[flag] != flags_after[flag]:
            effects.append(("Protect starts offering " if flags_after[flag]
                            else "Protect stops offering ") + label + ".")
    if flags_after["supportDeepMode"] and not flags_before["supportDeepMode"]:
        effects.append("While Protect's Deep Understanding is on, it stops asking this key "
                       "for tags.")
    for module in env_schema.MODULES:
        device = env_schema.DEVICES.get(module["id"])
        if device is None or not changed.intersection(device["keys"]):
            continue
        now = _effective_choice(device, values, hw)
        new = _effective_choice(device, after, hw)
        if now != new:
            label = next((c["label"] for c in device["choices"] if c["id"] == new),
                         "the device set")
            effects.append(f"Loads {module['name']} on {label} when the key starts.")
    if after_on["vlm"] and str(after.get("DIYKEY_VLM") or "").strip() == "openai" and \
            not str(after.get("DIYKEY_VLM_URL") or "").lower().startswith(("http://",
                                                                           "https://")):
        effects.append("AI Summary needs a chat completions URL: without one, Protect is "
                       "offered summaries that never come.")
    if str(after.get("DIYKEY_STT") or "").strip() == "openai" and \
            not flags_after["supportStt"]:
        effects.append("Speech to text stays off until a transcription URL is set.")
    if after_on["e5"] != after_on["rerank"] and \
            (before_on["e5"], before_on["rerank"]) != (after_on["e5"], after_on["rerank"]):
        effects.append("Deep Analysis search and the Reranker only work together: with one of "
                       "them, Protect finds no sessions.")
    device_keys = {k for d in env_schema.DEVICES.values() for k in d["keys"]}
    tuned = [m["name"] for m in env_schema.MODULES
             if any(s["key"] in changed and s["key"] not in device_keys
                    for s in m["settings"])]
    if tuned:
        effects.append("New settings for " + ", ".join(tuned) + ".")
    if any(s["key"] in changed for s in env_schema.SYSTEM):
        effects.append("New key settings.")
    return {"lines": lines, "effects": effects, "errors": errors}


def describe_modules(values, exists=None, hw=None, warmup=None, sent_flags=None,
                     now_flags=None):
    """Render-ready module rows. `exists` checks a model path (os.path.exists by default); `hw`
    replaces hardware() for a test. `warmup` and `sent_flags` are the core's runtime.json
    sections; `now_flags` what the running core would send (advertised(..., exact=True))."""
    exists = exists or os.path.exists
    rows = []
    on_by_id = _module_states(values)
    for module in env_schema.MODULES:
        settings = []
        for spec in module["settings"]:
            value = values.get(spec["key"], "")
            if spec["kind"] == "bool":
                present = env_schema.as_bool(value, bool(spec["default"]))
            else:
                present = bool(str(value or "").strip())
            display = "" if value is None else str(value)
            if spec["kind"] == "select" and not display.strip():
                display = str(spec["default"])
            settings.append({
                **spec,
                "value": "" if spec["secret"] else display,
                "set": present,
                "source": "env",
            })
        ready, ready_detail = _ready(module, values, exists)
        row = {
            "id": module["id"], "name": module["name"], "what": module["what"],
            "code": module["code"], "runs": module["runs"], "needs": module["needs"],
            "build_note": module["build_note"], "settings": settings,
            "on": bool(on_by_id[module["id"]]),
            "ready": ready, "ready_detail": ready_detail,
            "enable": dict(module["enable"]), "warmup": list(module["warmup"]),
        }
        row["fail_reason"] = fail_reason(module, warmup)
        row["protect_flags"] = [
            {"name": name, "sent": flag_value(sent_flags, name),
             "now": (now_flags or {}).get(name)} for name in module["flags"]]
        row["protect_flag"] = row["protect_flags"][0] if row["protect_flags"] else None
        row["model_slots"] = model_slots(module, values)
        if module["enable"].get("key"):
            row["enable"]["value"] = str(values.get(module["enable"]["key"], ""))
        device = describe_device(module["id"], values, hw, where=str(
            ((warmup or {}).get(module["id"]) or {}).get("where") or ""))
        if device is not None:
            row["device"] = device
        rows.append(row)
    return rows
