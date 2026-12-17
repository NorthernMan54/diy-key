# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""The settings the local web UI may read and write in diykey.env.

One place lists every editable key, its type and its limits. The UI renders this
catalog; the env writer validates against it, so a browser cannot invent a key or
write a value the target's env parser would read differently.

It also offers each module's devices as choices, from the hardware this process can
see, and previews what a change would do before it is saved.
"""
import math
import os
import re

from diykey.core import urls

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


OFF_VALUES = {"0", "false", "no", "off"}


VLM_BACKENDS = ("off", "mlx", "transformers", "openai", "cloud")


STT_BACKENDS = ("off", "mlx", "openai")


_SAFE_TEXT = re.compile(r"^[^\x00-\x1f\x7f#\"'\\]*$")


_TOKEN = re.compile(r"^[A-Za-z0-9_.:/@+=-]*$")


_CSV = re.compile(r"^[A-Za-z0-9_.:,-]*$")


def setting(key, label, kind, default="", help="", choices=None, minimum=None,
            maximum=None, secret=False, advanced=False, placeholder="", unit="", model=False,
            service=""):
    """`model` marks a setting that names a model file, folder or server model.
    `service` puts a key setting under that row of System › Services (empty: the key core)."""
    return {
        "key": key, "label": label, "kind": kind, "default": default, "help": help,
        "choices": list(choices or []), "min": minimum, "max": maximum,
        "secret": bool(secret or kind == "secret"), "advanced": advanced,
        "placeholder": placeholder, "unit": unit, "model": bool(model),
        "service": service,
    }


def module(id, name, what, code, runs="", needs="", enable=None, settings=(),
           build_note="", flags=(), warmup=()):
    """`flags`: the getInfo flags the feature shows in Protect, the main one first.
    `warmup`: the names the key core gives this feature's start-up loads (runtime.json)."""
    return {
        "id": id, "name": name, "what": what, "code": code, "runs": runs, "needs": needs,
        "enable": enable or {"control": "none"}, "settings": list(settings),
        "build_note": build_note, "flags": list(flags),
        "warmup": list(warmup),
    }


MODULES = [
    module(
        "tags", "Object tags",
        "Tags and a description on every event, from the detector and optionally RAM++.",
        "ram_tagger.py", "YOLOv9-s 320 ONNX", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_RAM_MODEL", "kind": "path",
                "label": "Detector"},
        flags=["supportRecognizeAnything"], warmup=["detector", "RAM++"],
        build_note="RAM++ is a Docker build option (DIYKEY_WITH_RAM_PLUS=1). Elsewhere, "
                   "point DIYKEY_RAM_PLUS_MODEL at an export.",
        settings=[
            setting("DIYKEY_RAM_DEVICE", "Device", "text",
                    help="Empty, rknn (Rockchip NPU), or an OpenVINO device; the detector "
                         "uses the .rknn file beside DIYKEY_RAM_MODEL when set to rknn.",
                    placeholder="CPU"),
            setting("DIYKEY_RAM_PLUS_MODEL", "RAM++ model", "path",
                    help="Optional second-stage tagger, ONNX.", model=True),
            setting("DIYKEY_RAM_TAGS", "Protect tag list", "path",
                    help="ram_tags.csv copied from your own console; without it RAM++ keeps "
                         "only a small built-in set.", model=True),
            setting("DIYKEY_RAM_PLUS_MAX", "Tags per image", "int", 16, minimum=1,
                    maximum=100),
            setting("DIYKEY_CLIP_TAG_BLEND", "Tag text blend", "float", 0.1,
                    minimum=0, maximum=1, unit="0 to 1",
                    help="Share of the object's tag text mixed into stored picture vectors."),
            setting("DIYKEY_CLIP_VETO", "Animal veto", "float", 0.9, minimum=0, maximum=1,
                    help="Drop claimed animal tags when CLIP is this sure it is something "
                         "else. 0 turns it off.", advanced=True),
        ]),
    module(
        "clip", "Find Anything",
        "Picture search and AI Trigger rules, from CLIP image and text vectors.",
        "clip_embed.py", "CLIP ViT-L/14, 768-d", "Key core and the nl-search socket",
        enable={"control": "switch", "key": "DIYKEY_CLIP", "kind": "flag"},
        flags=["supportImageSearch"], warmup=["CLIP", "CLIP labels"],
        build_note="CLIP is built into the Docker image (DIYKEY_WITH_CLIP=0 leaves it out). "
                   "Elsewhere open_clip downloads it on first use.",
        settings=[
            setting("DIYKEY_CLIP_MODEL", "Model", "path",
                    help="OpenVINO IR folder or an open_clip model name; empty uses the "
                         "built-in default.", model=True),
            setting("DIYKEY_CLIP_DEVICE", "Device", "text",
                    help="OpenVINO device, e.g. CPU or GPU.", placeholder="CPU"),
            setting("DIYKEY_CLIP_FP16", "FP16", "bool", False,
                    help="Half-precision weights on MPS/CUDA; needs a restart after the "
                         "first conversion.", advanced=True),
            setting("DIYKEY_NL_SEARCH", "nl-search socket", "bool", True,
                    help="The :7443 search socket. Off disables Find Anything."),
        ]),
    module(
        "reid", "Person re-ID",
        "Vectors so tap-to-find matches the same person across cameras.",
        "reid_model.py", "OSNet-AIN x1.0, 512-d", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_REID_MODEL", "kind": "path",
                "label": "Model"},
        flags=["supportPersonReId"], warmup=["re-ID"],
        settings=[
            setting("DIYKEY_REID_DEVICE", "Device", "text",
                    help="GPU, CPU-OV (OpenVINO) or empty for onnxruntime.",
                    placeholder="onnxruntime"),
            setting("DIYKEY_PERSON_REID", "Offer person re-ID", "bool", True,
                    help="Tells Protect the key can re-identify people across cameras."),
        ]),
    module(
        "face", "Faces",
        "Finds faces and groups them on the Faces page.",
        "face_recog.py", "YuNet + SFace / RKNN", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_FACE", "kind": "flag"},
        flags=["supportFaceRecognition"], warmup=["face"],
        settings=[
            setting("DIYKEY_FACE_MODELS", "Model folder", "path",
                    help="Folder with the YuNet detector and SFace embedder.", model=True),
            setting("DIYKEY_FACE_MIN_PX", "Smallest face", "int", 40, minimum=0,
                    maximum=512, unit="px"),
            setting("DIYKEY_FACE_THRESH", "Detector floor", "float", 0.8, minimum=0,
                    maximum=1),
            setting("DIYKEY_FACE_MAX_ALIGN_RMS", "Alignment limit", "float", 12,
                    minimum=0, unit="px",
                    help="Lower keeps only frontal faces. 0 turns the gate off."),
            setting("DIYKEY_FACE_MIN_SHARPNESS", "Sharpness floor", "float", 20,
                    minimum=0, advanced=True),
            setting("DIYKEY_FACE_MAX_LANDMARK_ERR", "Landmark error", "float", 20,
                    minimum=0, unit="px", advanced=True),
        ]),
    module(
        "enhance", "Face Enhance",
        "Sharpens a face when someone presses Enhance on the Faces page.",
        "face_enhance.py", "GFPGAN v1.3", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_FACE_ENHANCE", "kind": "flag"},
        flags=["supportFaceEnhancement"], warmup=["face enhance"],
        build_note="GFPGAN is a Docker build option (DIYKEY_WITH_FACE_ENHANCE=1). Elsewhere, "
                   "set a model path.",
        settings=[
            setting("DIYKEY_FACE_ENHANCE_MODEL", "Model", "path",
                    help="GFPGAN ONNX, 512x512 input.", model=True),
            setting("DIYKEY_FACE_ENHANCE_SCALE", "Output size", "select", "2",
                    choices=["1", "2", "3", "4"], unit="x",
                    help="How much larger the enhanced face comes back. At most 1024 px a "
                         "side."),
            setting("DIYKEY_FACE_ENHANCE_PROVIDER", "Provider", "text",
                    help="coreml, mlprogram or cpu on macOS; empty picks the default.",
                    advanced=True),
        ]),
    module(
        "lpr", "Licence plates",
        "Plate number, colour and vehicle type on vehicle cards.",
        "lpr.py", "fast-alpr: plate detector + OCR", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_LPR", "kind": "flag"},
        flags=["supportLicensePlateRecognition"], warmup=["LPR"],
        settings=[
            setting("DIYKEY_LPR_THRESH", "Detector floor", "float", 0.5, minimum=0,
                    maximum=1),
            setting("DIYKEY_LPR_MIN_PX", "Smallest plate", "int", 60, minimum=0,
                    unit="px"),
            setting("DIYKEY_LPR_OCR_MIN", "OCR confidence floor", "float", 0.4,
                    minimum=0, maximum=1, unit="score"),
            setting("DIYKEY_LPR_FUSION", "Read across frames", "bool", False,
                    help="Combines every frame of a vehicle into one plate, and checks European "
                         "plate formats. Fewer wrong plates."),
            setting("DIYKEY_LPR_FUSION_MIN_PX", "Smallest plate across frames", "int", 24,
                    minimum=0, unit="px", advanced=True),
            setting("DIYKEY_LPR_FUSION_FRAMES", "Extra frames per vehicle", "int", 6,
                    minimum=0, maximum=20, advanced=True,
                    help="With reading across frames: more frames of each vehicle, the sharpest "
                         "while it is close. 0 reads only the frames Protect points at."),
            setting("DIYKEY_LPR_KNOWN", "Match known plates", "bool", True,
                    help="With reading across frames: a read one unsure character away from a "
                         "plate the key has sent often is sent as that plate."),
            setting("DIYKEY_LPR_COOLDOWN_MIN", "Parked car pause", "int", 60, minimum=0,
                    unit="min",
                    help="With reading across frames: the same plate at the same spot on a "
                         "camera is sent again only after this long. 0 sends every read."),
            setting("DIYKEY_LPR_OCR_MODEL", "OCR model", "text",
                    help="A fast-plate-ocr model name or a local folder.", model=True),
            setting("DIYKEY_LPR_DETECTOR_MODEL", "Detector model", "text",
                    advanced=True, model=True),
        ]),
    module(
        "package", "Package detection",
        "Parcels left at the door, on the cameras you list.",
        "package_detect.py", "OWLv2 B/16", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_PACKAGE_MODEL", "kind": "path",
                "label": "Model"},
        warmup=["package"],
        build_note="OWLv2 is a Docker build option (DIYKEY_WITH_PACKAGE=1). Elsewhere, set "
                   "a model path.",
        settings=[
            setting("DIYKEY_PACKAGE_CAMERAS", "Cameras", "csv",
                    help="Protect camera ids. Empty checks no camera."),
            setting("DIYKEY_PACKAGE_MIN", "Detector floor", "float", 0.25, minimum=0,
                    maximum=1),
            setting("DIYKEY_PACKAGE_FRAMES", "Frames per event", "int", 2, minimum=1,
                    maximum=20),
            setting("DIYKEY_PACKAGE_DEVICE", "Device", "text",
                    help="CPU-OV or GPU for OpenVINO, or CPU; empty uses Core ML on a Mac, "
                         "onnxruntime on the CPU elsewhere."),
        ]),
    module(
        "e5", "Deep Analysis search",
        "Text vectors for Deep Analysis search.",
        "e5_embed.py", "multilingual-e5-small, 384-d", "Key core and PostgreSQL",
        enable={"control": "switch", "key": "DIYKEY_E5_MODEL", "kind": "path",
                "label": "Model"},
        warmup=["e5"],
        build_note="Docker: compose.session-search.yaml sets this. PostgreSQL needs the "
                   "search extensions from the same file.",
        settings=[
            setting("DIYKEY_E5_DEVICE", "Device", "text",
                    help="ONNX Runtime or OpenVINO device; empty picks the default."),
            setting("DIYKEY_DESC_EMBED", "Embed descriptions", "bool", True,
                    help="Store an e5 vector for each description."),
        ]),
    module(
        "rerank", "Reranker",
        "Puts the best Deep Analysis results first; answers PostgreSQL's rerank() call.",
        "rerank_server.py", "ms-marco-MiniLM-L6-v2", "Key core and PostgreSQL",
        enable={"control": "switch", "key": "DIYKEY_RERANK_MODEL", "kind": "path",
                "label": "Model"},
        warmup=["rerank"],
        build_note="Docker: compose.session-search.yaml sets this.",
        settings=[
            setting("DIYKEY_RERANK_DEVICE", "Device", "text",
                    help="Empty uses onnxruntime on the CPU."),
        ]),
    module(
        "vlm", "AI Summary",
        "Event summaries, and Deep Understanding descriptions when Protect has deep mode on.",
        "vlm_describe.py", "MLX, transformers or an OpenAI-compatible server",
        "A model backend",
        enable={"control": "select", "key": "DIYKEY_VLM", "kind": "backend",
                "choices": list(VLM_BACKENDS)},
        flags=["supportAiSummary", "supportDeepMode"], warmup=["VLM"],
        settings=[
            setting("DIYKEY_VLM_MODEL", "Model", "text",
                    help="An MLX repo, a local model folder, or the server's model name.",
                    model=True),
            setting("DIYKEY_VLM_URL", "Chat completions URL", "url",
                    help="Full URL, e.g. http://127.0.0.1:8000/v3/chat/completions."),
            setting("DIYKEY_VLM_API_KEY", "API key", "secret",
                    help="Sent as a bearer token when set."),
            setting("DIYKEY_DEEP_MODE", "Deep Understanding", "bool", False,
                    help="Advertise deep mode. While Protect's Deep Understanding is on it "
                         "stops asking this key for tags."),
            setting("DIYKEY_DESCRIBE_ATTRS", "Describe attributes", "bool", False,
                    help="Answer Protect's own describe prompts with the summary model."),
            setting("DIYKEY_VLM_VEHICLE_DETAIL", "Vehicle brand, model, year", "bool", False,
                    help="Off by default: small models guess these wrong."),
            setting("DIYKEY_VLM_TIMEOUT", "Summary timeout", "int", 14, minimum=1,
                    maximum=600, unit="s"),
            setting("DIYKEY_VLM_ATTR_TIMEOUT", "Attribute timeout", "int", 20, minimum=1,
                    maximum=600, unit="s"),
            setting("DIYKEY_DESCRIBE_DEADLINE_S", "Give up after", "int", 170, minimum=10,
                    maximum=1800, unit="s",
                    help="Seconds from Protect's request; keep it under 180."),
            setting("DIYKEY_VLM_QUEUE", "Own summary queue", "bool", True, advanced=True),
            setting("DIYKEY_VLM_EVENT_CONTEXT", "Whole-frame summaries", "bool", True,
                    advanced=True),
        ]),
    module(
        "stt", "Speech to text",
        "Captions for the cameras you allow, from Whisper in the key (Apple Silicon) or an "
        "OpenAI-compatible server.",
        "speech_to_text.py", "Whisper via mlx-audio or an OpenAI-compatible server",
        "mlx-audio or a speech server",
        enable={"control": "select", "key": "DIYKEY_STT", "kind": "backend",
                "choices": list(STT_BACKENDS)},
        flags=["supportStt"], warmup=["STT"],
        build_note="Docker: compose.stt.yaml runs the server. Apple Silicon Mac: mlx runs "
                   "Whisper in the key. Otherwise point the URL at your own Whisper endpoint.",
        settings=[
            setting("DIYKEY_STT_URL", "Transcription URL", "url",
                    help="Full URL, e.g. http://127.0.0.1:8001/v3/audio/transcriptions."),
            setting("DIYKEY_STT_MODEL", "Model name", "text", model=True,
                    help="With mlx, empty uses Whisper small."),
            setting("DIYKEY_STT_API_KEY", "API key", "secret",
                    help="Sent as a bearer token when set."),
            setting("DIYKEY_STT_LANGUAGE", "Language", "text",
                    help="ISO-639-1 code; empty lets the model detect it."),
            setting("DIYKEY_STT_CAMERAS", "Cameras", "csv",
                    help="Protect camera ids. Empty transcribes every camera Protect sends."),
        ]),
]


SYSTEM = [
    setting("DIYKEY_IDLE_UNLOAD_MIN", "Unload idle models after", "int", 60, minimum=0,
            unit="min", help="Frees Face Enhance and the summary and mlx speech models after "
                             "they sit unused. Empty keeps them loaded."),
    setting("DIYKEY_TASK_WORKERS", "Task workers", "int", 1, minimum=1, maximum=32,
            help="Events the key works on at the same time."),
    setting("DIYKEY_TASK_QUEUE_MAX", "Queue limit", "int", 200, minimum=1, maximum=100000),
    setting("DIYKEY_TASK_DROP_AGE_S", "Drop a task after", "int", 900, minimum=1,
            unit="s", advanced=True),
    setting("DIYKEY_PREFETCH_WORKERS", "Clips fetched ahead", "int", 2, minimum=0,
            maximum=32, help="Clips downloaded while the key works on earlier events.",
            advanced=True),
    setting("DIYKEY_TORCH_THREADS", "Processor threads", "int", 8, minimum=1, maximum=256,
            help="CPU threads each model may use.", advanced=True),
    setting("DIYKEY_PSQL_BUDGET_GB", "Search database budget", "int", 0, minimum=0,
            unit="GB", help="Used space that counts as full. 0 turns the budget off.",
            advanced=True, service="database"),
    setting("DIYKEY_MODELD_MODE", "Inference daemon", "select", "auto",
            choices=["auto", "local", "remote", "off"],
            help="auto discovers an existing daemon, local starts one here, remote uses the "
                 "URL below, off disables sharing."),
    setting("DIYKEY_MODELD_URL", "Remote inference URL", "url", "",
            help="Only with Inference daemon = remote, for example http://192.0.2.20:8090."),
    setting("DIYKEY_MODELD_TOKEN", "Remote inference token", "secret", "",
            help="Bearer token for the remote inference URL."),
    setting("DIYKEY_MODELD_FALLBACK", "Remote detector fallback", "select", "",
            choices=["", "local"],
            help="Set to local to load the local detector when shared inference is unavailable."),
    setting("DIYKEY_FACE_MODE", "Face model mode", "select", "local",
            choices=["local", "remote"],
            help="remote sends face crops to the shared /faces endpoint; local uses the key's models."),
    setting("DIYKEY_FACE_MODELD_URL", "Face inference URL", "url", "",
            help="Blank uses the remote inference URL."),
    setting("DIYKEY_FACE_MODELD_TOKEN", "Face inference token", "secret", "",
            help="Blank uses the remote inference token."),
    setting("DIYKEY_FACE_FALLBACK", "Remote face fallback", "select", "",
            choices=["", "local"],
            help="Set to local to load the local face models when shared inference is unavailable."),
    setting("DIYKEY_LPR_MODE", "Plate model mode", "select", "local",
            choices=["local", "remote"],
            help="remote sends plate crops to the shared /lpr endpoint; local uses the key's models."),
    setting("DIYKEY_LPR_MODELD_URL", "Plate inference URL", "url", "",
            help="Blank uses the remote inference URL."),
    setting("DIYKEY_LPR_MODELD_TOKEN", "Plate inference token", "secret", "",
            help="Blank uses the remote inference token."),
    setting("DIYKEY_LPR_FALLBACK", "Remote plate fallback", "select", "",
            choices=["", "local"],
            help="Set to local to load the local plate models when shared inference is unavailable."),
]


MODULE_BY_ID = {m["id"]: m for m in MODULES}


SETTINGS = {}


for _module in MODULES:
    for _setting in _module["settings"]:
        SETTINGS[_setting["key"]] = _setting


for _setting in SYSTEM:
    SETTINGS[_setting["key"]] = _setting


# The enable controls are written by the same form, so they must validate too.
for _module in MODULES:
    _control = _module["enable"]
    _key = _control.get("key")
    if not _key or _key in SETTINGS:
        continue
    if _control.get("kind") == "flag":
        SETTINGS[_key] = setting(_key, _module["name"], "bool", True)
    elif _control.get("kind") == "path":
        SETTINGS[_key] = setting(_key, _control.get("label") or _module["name"], "path", "",
                                 model=True)
    elif _control.get("kind") == "backend":
        SETTINGS[_key] = setting(_key, _module["name"], "select", "off",
                                 choices=_control.get("choices") or [])


_OPENVINO_DEVICES = [
    # OpenVINO where it is installed: several times faster than onnxruntime on the same CPU.
    {"id": "cpu", "label": "CPU", "detail": "the CPU", "value": "", "openvino": "CPU-OV"},
    {"id": "gpu", "label": "GPU", "detail": "Intel GPU through OpenVINO", "value": "GPU",
     "needs": "igpu"},
    {"id": "npu", "label": "NPU", "detail": "Intel NPU through OpenVINO", "value": "NPU",
     "needs": "npu"},
]


_TEXT_DEVICES = [d for d in _OPENVINO_DEVICES if d["id"] != "npu"]


_TEXT_MISSING = {"npu": "The NPU can't take text of varying length"}


# Where each module's models run, offered as choices. "accel" sets two keys together:
# ov_session.py reads DIYKEY_OPENVINO_DEVICE only while DIYKEY_ACCEL=openvino.
DEVICES = {
    "tags": {"kind": "accel", "keys": ["DIYKEY_ACCEL", "DIYKEY_OPENVINO_DEVICE",
                                      "DIYKEY_RAM_DEVICE"], "choices": [
        {"id": "cpu", "label": "CPU", "detail": "the CPU",
         "env": {"DIYKEY_ACCEL": "", "DIYKEY_OPENVINO_DEVICE": "", "DIYKEY_RAM_DEVICE": ""},
         "openvino": {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "CPU",
                      "DIYKEY_RAM_DEVICE": ""}},
        {"id": "gpu", "label": "GPU", "detail": "Intel GPU through OpenVINO",
         "env": {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "GPU",
                 "DIYKEY_RAM_DEVICE": ""},
         "needs": "igpu"},
        {"id": "npu", "label": "NPU", "detail": "Intel NPU through OpenVINO",
         "env": {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "NPU",
                 "DIYKEY_RAM_DEVICE": ""},
         "needs": "npu"},
        {"id": "npu", "label": "NPU", "detail": "Rockchip NPU through RKNN",
         "env": {"DIYKEY_ACCEL": "", "DIYKEY_OPENVINO_DEVICE": "",
                 "DIYKEY_RAM_DEVICE": "rknn"},
         "needs": "rockchip_npu"}]},
    "clip": {"kind": "key", "key": "DIYKEY_CLIP_DEVICE",
             "note": "Applies to an OpenVINO model folder; open_clip picks MPS or CUDA itself.",
             # Its f16 image vectors drift to 0.96 cosine from the stored f32 ones.
             "missing": {"npu": "The NPU changes the picture vectors too much for search"},
             "choices": [
                 {"id": "cpu", "label": "CPU", "detail": "the CPU", "value": ""},
                 {"id": "gpu", "label": "GPU", "detail": "Intel GPU through OpenVINO",
                  "value": "GPU", "needs": "igpu"}]},
    "reid": {"kind": "key", "key": "DIYKEY_REID_DEVICE", "choices": _OPENVINO_DEVICES},
    "package": {"kind": "key", "key": "DIYKEY_PACKAGE_DEVICE", "choices": _OPENVINO_DEVICES},
    "e5": {"kind": "key", "key": "DIYKEY_E5_DEVICE", "choices": _TEXT_DEVICES,
           "missing": _TEXT_MISSING},
    "rerank": {"kind": "key", "key": "DIYKEY_RERANK_DEVICE", "choices": _TEXT_DEVICES,
               "missing": _TEXT_MISSING},
    "face": {"kind": "key", "key": "DIYKEY_FACE_DEVICE", "choices": [
        {"id": "cpu", "label": "CPU", "detail": "YuNet + SFace", "value": ""},
        {"id": "npu", "label": "NPU",
         "detail": "RetinaFace on the Rockchip NPU; SFace 128-d on the CPU. Needs rknnlite and RetinaFace_mobile320.rknn",
         "value": "npu", "needs": "rockchip_npu"}]},
    "enhance": {"kind": "key", "key": "DIYKEY_FACE_ENHANCE_PROVIDER", "choices": [
        {"id": "coreml", "label": "Core ML", "detail": "Apple GPU and Neural Engine, else "
                                                       "the CPU", "value": "", "needs": "apple"},
        {"id": "mlprogram", "label": "Low memory",
         "detail": "Core ML MLProgram: far less memory; macOS picks the GPU, Neural "
                   "Engine or CPU",
         "value": "mlprogram", "needs": "apple"},
        {"id": "cpu", "label": "CPU", "detail": "onnxruntime on the CPU", "value": "cpu"}]},
}


for _device in DEVICES.values():
    _device.setdefault("keys", [_device.get("key")])


# The tags device keys belong to no settings list, but the env writer must accept them.
SETTINGS.setdefault("DIYKEY_ACCEL", setting("DIYKEY_ACCEL", "Accelerator", "select",
                                            choices=["openvino"]))


SETTINGS.setdefault("DIYKEY_FACE_DEVICE",
                    setting("DIYKEY_FACE_DEVICE", "Face device", "select", "",
                            choices=["", "npu"]))


SETTINGS.setdefault("DIYKEY_OPENVINO_DEVICE",
                    setting("DIYKEY_OPENVINO_DEVICE", "OpenVINO device", "text"))


def _feature_of():
    owners = {}
    for module in MODULES:
        if module["enable"].get("key"):
            owners[module["enable"]["key"]] = module["id"]
        for spec in module["settings"]:
            owners[spec["key"]] = module["id"]
    for module_id, device in DEVICES.items():
        for key in device["keys"]:
            owners.setdefault(key, module_id)
    for spec in SYSTEM:
        owners[spec["key"]] = "system"
    return owners


# The feature (module id, or "system") each key belongs to.
FEATURE_OF = _feature_of()


def pending_rows(keys):
    """[{key, feature, label}] for keys whose saved value the running core doesn't have."""
    return [{"key": key, "feature": FEATURE_OF.get(key, ""),
             "label": SETTINGS[key]["label"] if key in SETTINGS else key} for key in keys]


def is_off(value):
    return str(value or "").strip().lower() in OFF_VALUES


def path_set(value):
    """A model path counts only when it is not blank or an off value: the loaders treat
    0/off as off (core.config.model_path), so the console must not show it as on."""
    return bool(str(value or "").strip()) and not is_off(value)


def as_bool(value, default=False):
    if value is None or str(value).strip() == "":
        return default
    return not is_off(value)


# face_recog's default model folder and its two files (YUNET_FILE, SFACE_FILE); importing
# face_recog would pull numpy into the web UI.
FACE_DIR_DEFAULT = os.path.join(_ROOT, "models")


FACE_FILES = ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx")
FACE_RKNN_FILE = "RetinaFace_mobile320.rknn"


# The Protect feature behind each getInfo flag, for the preview's sentences.
FLAG_LABELS = {
    "supportRecognizeAnything": "object tags",
    "supportRetroactiveProcessing": "retroactive processing",
    "supportPersonReId": "person re-identification",
    "supportImageSearch": "Find Anything",
    "supportFaceRecognition": "face recognition",
    "supportFaceEnhancement": "Face Enhance",
    "supportLicensePlateRecognition": "licence plate recognition",
    "supportAiSummary": "AI Summary",
    "supportStt": "speech to text",
    "supportDeepMode": "Deep Understanding",
}


def validate(key, value):
    """(normalized string or None to clear, error). Values are stored unquoted."""
    spec = SETTINGS.get(key)
    if spec is None:
        return None, f"unknown setting {key}"
    if value is None:
        return "", ""
    if isinstance(value, bool):
        value = "1" if value else "0"
    text = str(value).strip()
    kind = spec["kind"]
    if text == "":
        return "", ""
    if not _SAFE_TEXT.match(text) or len(text) > 4096:
        return None, f"{key} contains a character the env files cannot carry safely"
    if kind == "bool":
        if text.lower() not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            return None, f"{key} must be on or off"
        return ("1" if text.lower() not in OFF_VALUES else "0"), ""
    if kind == "int":
        try:
            number = int(text, 10)
        except ValueError:
            return None, f"{key} must be a whole number"
        if spec["min"] is not None and number < spec["min"]:
            return None, f"{key} must be at least {spec['min']}"
        if spec["max"] is not None and number > spec["max"]:
            return None, f"{key} must be at most {spec['max']}"
        return str(number), ""
    if kind == "float":
        try:
            number = float(text)
        except ValueError:
            return None, f"{key} must be a number"
        if not math.isfinite(number):
            return None, f"{key} must be a finite number"
        if spec["min"] is not None and number < spec["min"]:
            return None, f"{key} must be at least {spec['min']}"
        if spec["max"] is not None and number > spec["max"]:
            return None, f"{key} must be at most {spec['max']}"
        return ("%g" % number), ""
    if kind == "select":
        if text not in spec["choices"]:
            return None, f"{key} must be one of {', '.join(spec['choices'])}"
        return text, ""
    if kind == "url":
        problem = urls.url_problem(text)
        if problem:
            return None, f"{key} {problem}"
        return text, ""
    if kind == "csv":
        if not _CSV.match(text):
            return None, f"{key} must be comma-separated ids"
        return text, ""
    if kind == "secret":
        if not _TOKEN.match(text):
            return None, f"{key} contains a character a token cannot carry"
        return text, ""
    if kind == "path":
        if not _SAFE_TEXT.match(text):
            return None, f"{key} is not a usable path"
        return text, ""
    # text
    if not _SAFE_TEXT.match(text):
        return None, f"{key} contains a character the env files cannot carry safely"
    return text, ""
