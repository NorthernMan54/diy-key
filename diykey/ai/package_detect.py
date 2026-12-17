# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parcels left in view, added to the event as the key's own package objects.

Protect makes package events only for cameras that detect packages themselves. A package object
in the RAM result (searchSnapshots, type "package") gives any camera's parcel a detection tile, a
Find Anything row and Alarm Manager AI Trigger matches (saveEventTagging, Protect 7.3.74), but not
Protect's own Package notification. A real AI Key never sends one, so this is opt-in per camera.
Each parcel is sent once: resending it at every later event would re-fire the AI Trigger.
"""
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid

import cv2
import numpy as np

from diykey.ai import clip_embed
from diykey.ai import ov_session
from diykey.ai import ram_tagger
from diykey.core import config

log = logging.getLogger("diykey.package")

# Snapshot trackerID = this + the package's index in the event. Above face (+100000) and plate
# (+200000) ids, so its multipart part never collides with theirs (ucp4_client._merge_images).
PACKAGE_TRACKER_OFFSET = 300000
OBJECT_TYPE = "package"
# Enabled rows of Protect's ram_tags.csv (7.3.74). "package" is the umbrella tag that
# nl_search.parse adds to every package query, so an AI Trigger's ramTagIds always overlap.
TAGS = ("package", "cardboard box", "box")
DEFAULT_MIN = 0.25
STRICT_EXTRA = 0.10        # added to the threshold when RAM++ cannot check the crop
WEAK_FACTOR = 0.6          # a box this fraction of the threshold only keeps a known parcel alive
NMS_IOU = 0.3
NEST = 0.4                 # of either box inside the other: one parcel boxed twice, IoU or not
MAX_PACKAGES = 3           # per event
MAX_CHECKS = 5             # RAM++ crop checks per event
MIN_PX = 12                # shortest side of a box, in frame pixels
MAX_AREA = 0.25            # of the frame: anything bigger is a door, a car or the porch itself
COVER = 0.5                # of the package box inside a person/vehicle box: carried, not left
BOX_WINDOW_MS = 500        # Protect's boxes this close to a frame's time are taken as in it
DEFAULT_FRAMES = 2
CROP_MARGIN = 0.15
SNAPSHOT_SCALE = 2.5       # the tile shows the parcel with some of its surroundings
SNAPSHOT_MIN_PX = 128

SUBDIR = "package_memory"
VERSION = 1
SAME_IOU = 0.3             # a known parcel's spot, with a matching fingerprint
BLIND_IOU = 0.5            # ... without one (other lighting, or no CLIP)
SAME_SIM = 0.8             # CLIP cosine between two looks of the same parcel
HIDDEN = 0.3               # of a spot covered by a person or vehicle: can't tell if it's empty
MISSING_EVENTS = 3
KEEP_MS = 7 * 86400000
MAX_ENTRIES = 10
MAX_EVENT_IDS = 32
LABEL_FILE = "label_seen"
# A reservation whose event never commits or releases it (an error before the POST) lapses
# after this, so the parcel is sent at a later event.
PENDING_MS = 15 * 60000

_state_dir = None
_locks_guard = threading.Lock()
_locks = {}
_warned = set()
_reserved = set()          # reservation ids of this process; any other found on disk is stale


def _warn_once(key, msg, *args):
    if key not in _warned:
        _warned.add(key)
        log.warning(msg, *args)



def model_path(env=None):
    return config.model_path("DIYKEY_PACKAGE_MODEL", env, what="package detection")


def cameras(env=None):
    """DIYKEY_PACKAGE_CAMERAS: Protect camera ids, comma or space separated, lowercased."""
    env = os.environ if env is None else env
    return frozenset(c.lower() for c in re.split(r"[\s,]+", env.get("DIYKEY_PACKAGE_CAMERAS") or "")
                     if c)


def enabled(env=None):
    return bool(model_path(env))


def enabled_for(camera_id, env=None):
    """On for this camera: a model is set and the camera is listed. Empty list = no camera."""
    return enabled(env) and bool(camera_id) and str(camera_id).lower() in cameras(env)


def min_score(env=None):
    env = os.environ if env is None else env
    raw = (env.get("DIYKEY_PACKAGE_MIN") or "").strip()
    if not raw:
        return DEFAULT_MIN
    try:
        value = float(raw)
    except ValueError:
        value = -1
    if not 0 < value < 1:
        _warn_once("min", "DIYKEY_PACKAGE_MIN=%r is not between 0 and 1; using %s", raw,
                   DEFAULT_MIN)
        return DEFAULT_MIN
    return value


def frame_count(env=None):
    env = os.environ if env is None else env
    raw = (env.get("DIYKEY_PACKAGE_FRAMES") or "").strip()
    return max(1, min(4, int(raw))) if raw.isdigit() else DEFAULT_FRAMES


def threshold(ram_checked, env=None):
    """The score a box needs: DIYKEY_PACKAGE_MIN with RAM++ checking the crop, stricter without."""
    base = min_score(env)
    return base if ram_checked else min(0.95, base + STRICT_EXTRA)


def confidence(score, thr):
    """0-100 integer for the object: 50 at the threshold, 100 at a score of 1."""
    if thr >= 1:
        return 50
    value = 50 + 50 * (float(score) - thr) / (1 - thr)
    return int(max(1, min(100, round(value))))


def tracker_id(index):
    return PACKAGE_TRACKER_OFFSET + int(index)



def _intersection(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def iou(a, b):
    inter = _intersection(a, b)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def covered(box, other):
    """Fraction of box inside other."""
    area = box[2] * box[3]
    return _intersection(box, other) / area if area > 0 else 0.0


def nms(cands, iou_max=NMS_IOU, nest=NEST):
    """Best first; a box is dropped when it overlaps a better one by more than iou_max, or when
    either lies nest or more inside the other (a part of a parcel, or a loose box around it)."""
    kept = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        if all(iou(c["box"], k["box"]) <= iou_max and covered(c["box"], k["box"]) < nest
               and covered(k["box"], c["box"]) < nest for k in kept):
            kept.append(c)
    return kept


def size_ok(box, width, height, min_px=MIN_PX, max_area=MAX_AREA):
    w_px, h_px = box[2] * width / 1000, box[3] * height / 1000
    return min(w_px, h_px) >= min_px and box[2] * box[3] <= max_area * 1e6


def not_carried(cands, blockers, ratio=COVER):
    """Candidates not mostly inside any person/vehicle box of the same frame."""
    return [c for c in cands if all(covered(c["box"], b) < ratio for b in blockers)]


def decode(logits, boxes, roles, side, width, height, floor):
    """Candidates [{box, score, other}] from the model's outputs for one frame.

    logits [N, Q] before the sigmoid, boxes [N, 4] cx, cy, w, h on 0..1 of the padded square
    whose side is `side` frame pixels (padding at the bottom/right). A box qualifies when its
    best package prompt reaches `floor` and beats every look-alike prompt."""
    roles = list(roles)
    pkg = [i for i, r in enumerate(roles) if r == "package"]
    other = [i for i, r in enumerate(roles) if r != "package"]
    scores = 1 / (1 + np.exp(-np.asarray(logits, np.float32)))
    best = scores[:, pkg].max(1)
    worst = scores[:, other].max(1) if other else np.zeros(len(best), np.float32)
    out = []
    for i in np.nonzero((best >= floor) & (best > worst))[0]:
        cx, cy, bw, bh = (float(v) * side for v in boxes[i])
        x0, y0 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
        x1, y1 = min(float(width), cx + bw / 2), min(float(height), cy + bh / 2)
        if x1 <= x0 or y1 <= y0:
            continue
        out.append({"box": [x0 * 1000 / width, y0 * 1000 / height,
                            (x1 - x0) * 1000 / width, (y1 - y0) * 1000 / height],
                    "score": float(best[i]), "other": float(worst[i])})
    return out


def crop(img, box, margin=CROP_MARGIN):
    h, w = img.shape[:2]
    x, y, bw, bh = box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000
    x0, y0 = max(0, int(x - bw * margin)), max(0, int(y - bh * margin))
    x1, y1 = min(w, int(round(x + bw * (1 + margin)))), min(h, int(round(y + bh * (1 + margin))))
    return img[y0:y1, x0:x1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None


def snapshot(img, box):
    """The tile: a square around the parcel with some context, as a JPEG."""
    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2] / 2) * w / 1000, (box[1] + box[3] / 2) * h / 1000
    side = max(SNAPSHOT_MIN_PX, SNAPSHOT_SCALE * max(box[2] * w, box[3] * h) / 1000)
    side = int(min(side, w, h))
    x0 = int(min(max(0, cx - side / 2), w - side))
    y0 = int(min(max(0, cy - side / 2), h - side))
    ok, buf = cv2.imencode(".jpg", img[y0:y0 + side, x0:x0 + side],
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes() if ok else b""



class Detector:
    """owlv2-package.onnx on onnxruntime (DIYKEY_PACKAGE_DEVICE unset or CPU) or OpenVINO
    (CPU-OV, GPU, NPU), loaded on first use. Unset on a Mac is Core ML on the Apple GPU. The prompts and preprocessing come from the model's
    metadata, written by export_owlv2.py."""

    def __init__(self, path, device=None):
        self.path = path
        self.device = (device if device is not None
                       else os.environ.get("DIYKEY_PACKAGE_DEVICE", "")).strip().upper()
        self._lock = threading.Lock()
        self._run = None
        self.where = None

    def _load(self):
        threads = config.torch_threads()
        if self.device == "" and _coreml_available():
            try:
                run, meta, where = _coreml_runner(self.path, threads)
            except Exception as e:  # noqa: BLE001 -- the CPU runs the same file
                log.warning("package: Core ML unavailable (%r); using the CPU", e)
                run, meta, where = _ort_runner(self.path, threads)
        elif self.device in ("", "CPU"):
            run, meta, where = _ort_runner(self.path, threads)
        else:
            try:
                run, meta, where = _openvino_runner(
                    self.path, "CPU" if self.device == "CPU-OV" else self.device, threads)
            except Exception as e:  # noqa: BLE001 -- onnxruntime runs the same file
                log.warning("package: OpenVINO %s unavailable (%r); using onnxruntime",
                            self.device, e)
                run, meta, where = _ort_runner(self.path, threads)
        info = json.loads(meta)
        self.roles = [p["role"] for p in info["prompts"]]
        self.size = int(info["size"])
        self.pad = float(info.get("pad", 0.5))
        self.mean = np.array(info["mean"], np.float32)
        self.std = np.array(info["std"], np.float32)
        if "package" not in self.roles:
            raise ValueError("the model has no package prompt")
        self._run, self.where = run, where
        log.info("package detector: %s on %s, prompts %s", self.path, where,
                 ", ".join(p["text"] for p in info["prompts"]))

    def prep(self, img_bgr):
        """(pixel_values, side): pad bottom/right to a square of grey, resize, normalise. Resizing
        first and padding after is the same picture, at a fraction of the work."""
        h, w = img_bgr.shape[:2]
        side = max(h, w)
        scale = self.size / side
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(img_bgr, (nw, nh), interpolation=interp), cv2.COLOR_BGR2RGB)
        canvas = np.full((self.size, self.size, 3), self.pad, np.float32)
        canvas[:nh, :nw] = rgb.astype(np.float32) / 255
        x = (canvas - self.mean) / self.std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), side

    def candidates(self, img_bgr, floor):
        """Boxes on this frame whose package score reaches floor (see decode)."""
        with self._lock:
            if self._run is None:
                self._load()
            x, side = self.prep(img_bgr)
            logits, boxes = self._run(x)
        h, w = img_bgr.shape[:2]
        return decode(logits[0], boxes[0], self.roles, side, w, h, floor)


def _ort_runner(path, threads):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map.get("diykey") or "{}"
    return (lambda x: sess.run(None, {"pixel_values": x})), meta, "onnxruntime CPU"


def _coreml_available():
    if sys.platform != "darwin":
        return False
    import onnxruntime as ort
    return "CoreMLExecutionProvider" in ort.get_available_providers()


def _coreml_cache(path):
    """The compiled model's folder, beside the model. onnxruntime finds a cached model by its path
    alone, so the folder is named after the file's size and time, and older ones are removed."""
    stat = os.stat(path)
    root = os.path.join(os.path.dirname(os.path.abspath(path)), ".coreml_cache")
    prefix = os.path.basename(path) + "-"
    name = f"{prefix}{stat.st_size:x}-{stat.st_mtime_ns:x}"
    os.makedirs(os.path.join(root, name), exist_ok=True)
    for other in os.listdir(root):
        if other.startswith(prefix) and other != name:
            shutil.rmtree(os.path.join(root, other), ignore_errors=True)
    return os.path.join(root, name)


def _coreml_runner(path, threads):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    # Not ALL: the Neural Engine is slower than the GPU for this model and takes longer to compile.
    sess = ort.InferenceSession(path, opts, providers=[
        ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
                                     "ModelCacheDirectory": _coreml_cache(path)}),
        "CPUExecutionProvider"])
    if "CoreMLExecutionProvider" not in sess.get_providers():
        raise RuntimeError("onnxruntime left Core ML out")
    meta = sess.get_modelmeta().custom_metadata_map.get("diykey") or "{}"

    def run(x):
        return sess.run(None, {"pixel_values": x})
    # A model Core ML accepts can still fail on its first run, so run it before relying on it.
    size = int(json.loads(meta)["size"])
    if not all(np.isfinite(o).all() for o in run(np.zeros((1, 3, size, size), np.float32))):
        raise RuntimeError("Core ML returned invalid numbers")
    return run, meta, "Core ML GPU"


def _openvino_runner(path, device, threads):
    import openvino as ov
    core = ov.Core()
    model = core.read_model(path)
    fw = model.get_rt_info()["framework"] if model.has_rt_info(["framework"]) else {}
    meta = fw["diykey"].astype(str) if "diykey" in fw else "{}"
    npu = device.startswith("NPU")
    config = ov_session.npu_config() if npu else {"INFERENCE_PRECISION_HINT": "f32"}
    if device == "CPU":
        config["INFERENCE_NUM_THREADS"] = threads
    elif device.startswith("GPU"):
        # LOW lets a shared iGPU run the NVR detector first: its detections create the events.
        config.update(GPU_QUEUE_PRIORITY="LOW", GPU_QUEUE_THROTTLE="LOW")
    compiled = core.compile_model(model, device, config)
    request = compiled.create_infer_request()
    outs = compiled.outputs

    def run(x):
        res = request.infer({0: x})
        return [res[o].copy() for o in outs]
    return run, meta, f"OpenVINO {device} {'f16' if npu else 'f32'}"


_detector = None
_detector_key = None
_detector_failed = None
_detector_lock = threading.Lock()


def detector():
    """The Detector for DIYKEY_PACKAGE_MODEL, or None (unset, or failed to load; a replaced
    model file is tried again)."""
    global _detector, _detector_key, _detector_failed
    path = model_path()
    if not path:
        return None
    key = (path, os.path.getmtime(path) if os.path.exists(path) else None)
    with _detector_lock:
        if _detector_failed == key:
            return None
        if _detector is None or _detector_key != key:
            _detector, _detector_key, _detector_failed = Detector(path), key, None
            try:
                _detector._load()
            except Exception as e:  # noqa: BLE001 -- events still go out, without packages
                log.warning("package detector %s failed to load (%r); off until the file "
                            "changes", path, e)
                _detector, _detector_failed = None, key
        return _detector


def warm_up():
    """Load the model and run it once, so the first event does not pay for it."""
    det = detector()
    if det is None:
        raise RuntimeError(f"{model_path()} did not load")
    det.candidates(np.zeros((256, 256, 3), np.uint8), 1.0)



def ram_check(ram_plus, img):
    """(passed, {tag: probability}) from RAM++ on a crop: passed when package, cardboard box or
    box clears RAM++'s own threshold for it. (None, {}) when RAM++ is not loaded or fails."""
    if ram_plus is None or img is None:
        return None, {}
    scores = ram_plus.scores(img, TAGS)
    if not scores:
        return None, {}
    return any(p >= t for p, t in scores.values()), {k: p for k, (p, _) in scores.items()}


def _blockers(tagger, img, frame_boxes):
    """Person and vehicle boxes in this frame: Protect's, plus the COCO detector's own (a carried
    box whose carrier Protect boxed a second earlier or later)."""
    out = list(frame_boxes)
    if tagger is not None:
        h, w = img.shape[:2]
        families = ram_tagger.FAMILY["person"] | ram_tagger.FAMILY["vehicle"]
        for label, _, (x, y, bw, bh) in tagger.detect(img):
            if label in families:
                out.append([x * 1000 / w, y * 1000 / h, bw * 1000 / w, bh * 1000 / h])
    return out


def frame_boxes(boxes, ms, window=BOX_WINDOW_MS):
    """The coords of [{ts, coord}] within window ms of a frame."""
    return [list(b["coord"]) for b in boxes or () if abs(int(b["ts"]) - int(ms)) <= window]


def find(det, frames, task_boxes, tagger=None, ram_plus=None):
    """(packages, weak, blockers) over the frames [(ms, img)]. RAM++ is slow on a CPU, so it
    checks only the best MAX_CHECKS boxes. Weak boxes are not sent; they only keep a known parcel
    in memory. Blockers are the last frame's person and vehicle boxes."""
    ram_on = ram_plus is not None and not getattr(ram_plus, "_failed", False)
    thr = threshold(ram_on)
    floor = thr * WEAK_FACTOR
    strong, weak, blockers = [], [], []
    for ms, img in frames:
        h, w = img.shape[:2]
        blockers = _blockers(tagger, img, frame_boxes(task_boxes, ms))
        cands = [c for c in det.candidates(img, floor) if size_ok(c["box"], w, h)]
        for c in not_carried(nms(cands), blockers):
            c.update(ms=int(ms), img=img)
            (strong if c["score"] >= thr else weak).append(c)
    found, checks = [], 0
    for c in nms(strong, NMS_IOU):
        if len(found) >= MAX_PACKAGES or checks >= MAX_CHECKS:
            weak.append(c)
            continue
        region = crop(c["img"], c["box"])
        checks += 1 if ram_on else 0
        passed, probs = ram_check(ram_plus if ram_on else None, region)
        if passed is False:
            log.info("package: box %s score %.2f at %s: RAM++ sees no package (%s)",
                     [round(v) for v in c["box"]], c["score"], c["ms"],
                     ", ".join(f"{k} {v:.2f}" for k, v in probs.items()))
            weak.append(c)
            continue
        if passed is None and c["score"] < threshold(False):
            weak.append(c)  # RAM++ failed mid-way: the stricter threshold applies
            continue
        c.update(crop=region, ram=probs, threshold=thr if passed else threshold(False))
        found.append(c)
    return found, weak, blockers



def _mode(img):
    return "night" if ram_tagger.is_greyscale(img) else "day"


def _unit(vec):
    if vec is None:
        return None
    v = np.asarray(vec, np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def match(entries, packages, weak, now_ms, hidden_boxes):
    """Which packages are new, and the memory after this event. Pure.

    entries: [{box, fp: {mode: vec}, first_ms, last_ms, missing}]; packages: [{box, fp, mode}]
    (fp a unit vector or None); weak: [{box}]; hidden_boxes: person/vehicle boxes in the last
    frame. Returns (new_packages, entries)."""
    entries = [dict(e, fp=dict(e.get("fp") or {})) for e in entries
               if now_ms - int(e.get("last_ms", now_ms)) <= KEEP_MS]
    seen, new = set(), []
    for p in packages:
        best, best_iou = None, 0.0
        for i, e in enumerate(entries):
            if i in seen:
                continue
            overlap = iou(p["box"], e["box"])
            stored = e["fp"].get(p.get("mode"))
            if p.get("fp") is not None and stored is not None:
                same = overlap >= SAME_IOU and float(np.dot(stored, p["fp"])) >= SAME_SIM
            else:
                same = overlap >= BLIND_IOU
            if same and overlap > best_iou:
                best, best_iou = i, overlap
        if best is None:
            new.append(p)
            entries.append(_entry(p, now_ms))
            seen.add(len(entries) - 1)
            continue
        e = entries[best]
        seen.add(best)
        e.update(last_ms=int(now_ms), missing=0)
        if p.get("fp") is not None and p.get("mode") not in e["fp"]:
            e["fp"][p["mode"]] = _stored(p["fp"])
    kept = []
    for i, e in enumerate(entries):
        if i not in seen and not e.get("pending"):
            if any(iou(w["box"], e["box"]) >= SAME_IOU for w in weak):
                e.update(last_ms=int(now_ms), missing=0)
            elif not any(covered(e["box"], b) >= HIDDEN for b in hidden_boxes):
                e["missing"] = int(e.get("missing", 0)) + 1
                if e["missing"] >= MISSING_EVENTS:
                    log.info("package: spot %s empty at %d events; forgotten",
                             [round(v) for v in e["box"]], e["missing"])
                    continue
        kept.append(e)
    kept.sort(key=lambda e: -e["last_ms"])
    return new, kept[:MAX_ENTRIES]


def _entry(p, now_ms):
    return {"box": [round(v, 1) for v in p["box"]],
            "fp": {p.get("mode"): _stored(p["fp"])} if p.get("fp") is not None else {},
            "first_ms": int(now_ms), "last_ms": int(now_ms), "missing": 0}


def _stored(vec):
    return None if vec is None else [round(float(v), 5) for v in vec]


def _safe_camera(camera_id):
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(camera_id))


def _path(state_dir, camera_id):
    return os.path.join(state_dir, SUBDIR, _safe_camera(camera_id) + ".json")


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") == VERSION and isinstance(data.get("entries"), list):
            data.setdefault("events", [])
            data["entries"] = [e for e in data["entries"] if not _stale(e)]
            return data
        log.warning("package memory %s has an unknown format; starting again", path)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError) as e:
        log.warning("package memory %s unreadable (%r); starting again", path, e)
    return {"version": VERSION, "entries": [], "events": []}


def _stale(entry, now=None):
    """A reservation no event in this process will settle: left by an earlier run, or lapsed."""
    pending = entry.get("pending")
    if not pending:
        return False
    now = time.time() * 1000 if now is None else now
    return pending.get("id") not in _reserved or now - int(pending.get("ms", 0)) > PENDING_MS


def _camera_lock(camera_id):
    with _locks_guard:
        return _locks.setdefault(str(camera_id), threading.Lock())


class Delivery:
    """What one event found: packages to send, and what it saw, merged into the camera's memory
    once Protect has them (commit) or dropped when it never got them (release).

    The new parcels are already in the memory as reservations, so an event running alongside
    does not send them too. Exactly one of commit or release settles them."""

    def __init__(self, packages=(), path=None, camera_id=None, event_id=None, seen=None,
                 token=None):
        self.packages = list(packages)
        self._path, self._camera, self._event = path, camera_id, event_id
        self._seen, self._token = seen, token
        self._settled = False

    def commit(self):
        """Merge this event into the current memory, and note that Protect now has a package
        label (nl_search). The memory may have changed since observe: other events committed."""
        if self._path is None or self._settled:
            return
        self._settled = True
        try:
            with _camera_lock(self._camera):
                store = _load(self._path)
                entries = [_settle(e, self._token) for e in store["entries"]]
                events = store["events"]
                if self._event not in events:
                    _, entries = match(entries, *self._seen)
                    events = (events + [self._event])[-MAX_EVENT_IDS:]
                config.atomic_write_json(self._path, {"version": VERSION, "entries": entries,
                                                      "events": events})
            if self.packages:
                mark_label_seen()
        except Exception as e:  # noqa: BLE001 -- the next event sends it again, no worse
            log.warning("package memory not saved: %r", e)
        finally:
            _reserved.discard(self._token)

    def release(self):
        """Drop this event's reservations: Protect did not take the result."""
        if self._path is None or self._settled:
            return
        self._settled = True
        try:
            if self._token is None:
                return
            with _camera_lock(self._camera):
                store = _load(self._path)
                entries = [e for e in store["entries"]
                           if (e.get("pending") or {}).get("id") != self._token]
                if len(entries) != len(store["entries"]):
                    config.atomic_write_json(self._path, dict(store, entries=entries))
        except Exception as e:  # noqa: BLE001 -- the reservation lapses after PENDING_MS
            log.warning("package reservation not released: %r", e)
        finally:
            _reserved.discard(self._token)


def _settle(entry, token):
    """The entry with this event's reservation turned into a parcel Protect has."""
    if token is None or (entry.get("pending") or {}).get("id") != token:
        return entry
    return {k: v for k, v in entry.items() if k != "pending"}


def observe(state_dir, camera_id, event_id, frames, blockers, tagger=None):
    """Delivery for one event's frames ({ms: path}) on an allow-listed camera. blockers:
    [{ts, coord}] person/vehicle boxes from the task. Never raises; an empty Delivery when off
    or on any problem."""
    if not enabled_for(camera_id) or not frames or not state_dir:
        return Delivery()
    try:
        return _observe(state_dir, camera_id, event_id, frames, blockers, tagger)
    except Exception as e:  # noqa: BLE001 -- the event's other results still go out
        log.warning("package detection failed for event %s: %r", event_id, e)
        return Delivery()


def _observe(state_dir, camera_id, event_id, frames, blockers, tagger):
    det = detector()
    if det is None:
        return Delivery()
    picked = sorted(frames)[-frame_count():]
    images = []
    for ms in picked:
        img = cv2.imread(frames[ms])
        if img is not None:
            images.append((int(ms), img))
    if not images:
        return Delivery()
    t0 = time.monotonic()
    plus = getattr(tagger, "plus", None)
    found, weak, hidden = find(det, images, blockers, tagger, plus)
    ram_tagger._prof_add("package", t0, calls=len(images))
    if found and not clip_embed.enabled():
        _warn_once("clip", "package: CLIP is off, so packages get a tile but no search row "
                   "and no AI Trigger")
    for p in found:
        t0 = time.monotonic()
        p["raw"] = clip_embed.image_embed(p["crop"])
        ram_tagger._prof_add("clipemb", t0)
        p["fp"] = _unit(p["raw"])
        p["mode"] = _mode(p["img"])
    now = images[-1][0]
    path = _path(state_dir, camera_id)
    token = None
    # Held from load to reservation: two events must not both find the same parcel new.
    with _camera_lock(camera_id):
        store = _load(path)
        if event_id in store["events"]:
            log.info("event %s: package memory already saw this event", event_id)
            return Delivery()
        new, _ = match(store["entries"], found, weak, now, hidden)
        if new:
            token = uuid.uuid4().hex
            _reserved.add(token)
            pending = {"id": token, "ms": int(time.time() * 1000)}
            store["entries"] += [dict(_entry(p, now), pending=pending) for p in new]
            try:
                config.atomic_write_json(path, store)
            except Exception as e:  # noqa: BLE001 -- sent anyway; commit still records it
                log.warning("package reservation not saved: %r", e)
    for p in found:
        if not any(p is n for n in new):
            log.info("event %s: package at %s still there (score %.2f); not sent again",
                     event_id, [round(v) for v in p["box"]], p["score"])
    packages = []
    for i, p in enumerate(new):
        conf = confidence(p["score"], p["threshold"])
        packages.append({
            "trackerID": tracker_id(i), "keyMomentMs": p["ms"], "box": p["box"],
            "score": p["score"], "confidence": conf, "tags": _tags(p, conf),
            "imgEmbed": p["raw"], "jpeg": snapshot(p["img"], p["box"])})
        log.info("event %s: package %d at %s, score %.2f (needs %.2f), confidence %d%s",
                 event_id, tracker_id(i), [round(v) for v in p["box"]], p["score"],
                 p["threshold"], conf,
                 ", RAM++ " + ", ".join(f"{k} {v:.2f}" for k, v in p["ram"].items())
                 if p["ram"] else "")
    # Only what match reads: the frames themselves need not live until the POST.
    seen = ([{k: p[k] for k in ("box", "fp", "mode")} for p in found],
            [{"box": w["box"]} for w in weak], now, hidden)
    return Delivery(packages, path, camera_id, event_id, seen, token)


def _tags(p, conf):
    """[{tag, confScore}] for the package, best first: RAM++'s probability for each tag when it
    checked the crop, otherwise the object's confidence on 0..1."""
    base = round(conf / 100, 3)
    probs = p.get("ram") or {}
    scores = {t: round(float(probs.get(t, base)), 3) for t in TAGS}
    scores["package"] = max(scores["package"], base)
    return [{"tag": t, "confScore": s} for t, s in sorted(scores.items(), key=lambda kv: -kv[1])]



def key_moment_entry(package, camera_id):
    """keyMomentsTags entry that makes Protect create the package object. Protect's snapshot
    schema requires every field; smartDetectSnapshot is only copied, as in lpr.build_lpr."""
    tid, wall = int(package["trackerID"]), int(package["keyMomentMs"])
    return {"keyMomentMs": wall, "tags": [dict(t) for t in package["tags"]],
            "confidence": int(package["confidence"]),
            "searchSnapshots": [{
                "clockBestMonotonic": wall, "clockBestWall": wall, "smartDetectHeatmap": "",
                "smartDetectSnapshot": f"/tmp/{camera_id}_{tid}.jpg",
                "smartDetectSnapshotName": "", "smartDetectSnapshotType": OBJECT_TYPE,
                "trackerID": tid}]}


def thumbnail_entry(package):
    """thumbnailTags entry for the same object: the CLIP embedding that gives it a search row and
    runs the AI Trigger rules. None without an embedding (CLIP off)."""
    if not package.get("imgEmbed"):
        return None
    tags = [dict(t) for t in package["tags"]]
    return {"trackerID": int(package["trackerID"]), "keyMomentMs": int(package["keyMomentMs"]),
            "tags": tags, "imgEmbed": clip_embed.blend(package["imgEmbed"],
                                                       [t["tag"] for t in tags])}


def images(packages):
    """{str(trackerID): JPEG} multipart parts for the packages."""
    return {str(p["trackerID"]): p["jpeg"] for p in packages if p.get("jpeg")}



def set_state_dir(path):
    global _state_dir
    _state_dir = path


def label_seen():
    """True once Protect has accepted a package object, which creates its package label. An
    exact "package" AI Trigger saved before that never fires (Protect parses a rule once)."""
    return bool(_state_dir) and os.path.exists(os.path.join(_state_dir, SUBDIR, LABEL_FILE))


def mark_label_seen():
    if not _state_dir or label_seen():
        return
    path = os.path.join(_state_dir, SUBDIR, LABEL_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%S\n"))
