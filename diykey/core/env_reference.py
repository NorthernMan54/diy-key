# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every user-facing DIYKEY_* setting, grouped and explained once.

The web console's settings (env_schema.MODULES and SYSTEM) are a subset: those are the ones it
can change. This module adds the rest and the words around them, so the three diykey.env
examples and docs/reference/settings.md are generated from one place (tools/gen_env_examples.py) and a
test fails when the code reads a setting this list lacks.

A key applies to every runtime unless `runtimes` says otherwise. `value` is the example value;
`values` overrides it per runtime, and `active` lists the runtimes whose example sets it
(uncommented) instead of showing it commented out.
"""

DOCKER, LINUX, MACOS = "docker", "linux", "macos"
RUNTIMES = (DOCKER, LINUX, MACOS)
_ALL = frozenset(RUNTIMES)

# Read by the code but not settings: set by the image, compose, run_all or the macOS wrapper.
INTERNAL = {
    "DIYKEY_CONTAINER": "set in the image so the key knows it runs in Docker",
    "DIYKEY_SUPERVISOR_PID": "run_all's pid, so the web console can ask it to restart",
    "DIYKEY_CONVERT_JOBS": "the converter's job folder, set by compose",
    "DIYKEY_MODEL_LIBRARY": "the model library folder inside the container, set by compose",
    "DIYKEY_CONVERT_PYTHON": "the local converter venv's Python, used by the opt-in auto-start",
    "DIYKEY_MODELD": "set to 0 to stop the local detector socket",
    "DIYKEY_MODELD_SOCKET": "the local detector socket shared with diy-port, set by run_all",
    "DIYKEY_RUN_JOB": "the converter entry point inside the inference image",
    "DIYKEY_RKNN_TARGET": "the Rockchip target for automatic ONNX to RKNN conversion",
    "DIYKEY_RKNN_PYTHON": "the RKNN Toolkit2 venv's Python, kept separate from torch 2.15",
    "DIYKEY_CLIP_EXPORT_PYTHON": "the CLIP exporter's own venv, set in the converter image",
    "DIYKEY_INSTANCE": "the macOS instance name, set by the service wrapper",
    "DIYKEY_LAUNCHD_LABEL": "the launchd label, set by the service wrapper",
    "DIYKEY_LOG": "the instance log file, set by the macOS service wrapper",
    "DIYKEY_PIDFILE": "the pid file, set by the macOS service wrapper",
    "DIYKEY_RESTART_FILE": "the file the macOS wrapper watches, set by it",
    "DIYKEY_PG_SOCKET": "the instance's PostgreSQL socket folder, set by the macOS service wrapper",
    "DIYKEY_PG_LOG": "the instance's PostgreSQL log, set by the macOS service wrapper",
    "DIYKEY_E5": "a retired switch; the key warns when it is still set",
}

# Variables of the Docker compose files (deploy/docker/.env), not of diykey.env.
COMPOSE = ("DIYKEY_PARENT_IFACE DIYKEY_SUBNET DIYKEY_GATEWAY DIYKEY_IP DIYKEY_MODELS_DIR "
           "DIYKEY_MODEL_LIBRARY_DIR DIYKEY_VLM_DIR DIYKEY_STT_DIR DIYKEY_STT_GRAPH DIYKEY_RENDER_DEVICE "
           "DIYKEY_RENDER_GID DIYKEY_NPU_DEVICE DIYKEY_CONVERT_CPUS DIYKEY_PG_SSL_DIR DIYKEY_WITH_CLIP "
           "DIYKEY_WITH_RAM_PLUS DIYKEY_WITH_FACE_ENHANCE DIYKEY_WITH_PACKAGE").split()

# Names that were renamed: the key still reads the old one, and says so in its log.
RENAMED = {
    "DIY_ORCHESTRATOR_ENDPOINT": "DIYKEY_ORCHESTRATOR_ENDPOINT",
    "DIY_ORCHESTRATOR_KEY": "DIYKEY_ORCHESTRATOR_KEY",
    "DIY_ORCHESTRATOR_CONTROL_KEY": "DIYKEY_ORCHESTRATOR_CONTROL_KEY",
    "DIY_ORCHESTRATOR_INTERVAL": "DIYKEY_ORCHESTRATOR_INTERVAL",
    "DIY_ORCHESTRATOR_COMMAND_WAIT": "DIYKEY_ORCHESTRATOR_COMMAND_WAIT",
    "DIY_ORCHESTRATOR_CA": "DIYKEY_ORCHESTRATOR_CA",
    "DIY_ORCHESTRATOR_COMMANDS_ENDPOINT": "DIYKEY_ORCHESTRATOR_COMMANDS_ENDPOINT",
    "DIY_ORCHESTRATOR_ALLOW_HTTP": "DIYKEY_ORCHESTRATOR_ALLOW_HTTP",
}

_IMG = "/opt/diy-key/diykey/models"


def key(name, value="", help="", runtimes=_ALL, values=None, active=(), local_only=False):
    """`local_only`: the orchestrator may not change it (it decides where pictures or audio go)."""
    return {"name": name, "value": value, "help": help, "runtimes": frozenset(runtimes),
            "values": dict(values or {}), "active": frozenset(active), "local_only": local_only}


def section(title, keys, note="", notes=None):
    return {"title": title, "keys": keys, "note": note, "notes": dict(notes or {})}


SECTIONS = [
    section("Identity", [
        key("DIYKEY_IFACE", "eth0", "Interface the identity is derived from (never bound).",
            runtimes=(LINUX, MACOS), values={MACOS: "en0"}, active=(LINUX, MACOS)),
        key("DIYKEY_MAC", "FCECDA000001", "Ubiquiti OUI FC:EC:DA plus three bytes of your choice, unique on the LAN.",
            runtimes=(LINUX, MACOS), active=(LINUX, MACOS)),
        key("DIYKEY_DEVICE_ID", "00000000-0000-4000-8000-000000000001", "A UUID; `uuidgen` makes one.",
            runtimes=(LINUX, MACOS), active=(LINUX, MACOS)),
        key("DIYKEY_HOSTNAME", "diy-key", runtimes=(LINUX, MACOS), active=(LINUX, MACOS)),
        key("DIYKEY_STATE_DIR", "", "Where adoption state lives: the instance's state/ folder. Set it "
            "only to use another folder.", runtimes=(MACOS,)),
        key("DIYKEY_SYSID", "0xa5f0", "The sysid Protect sees. The AI Key's is 0xa5f0."),
        key("DIYKEY_PLATFORM", "UP-AI-KEY", "The model string in ucp4 headers and getInfo."),
        key("DIYKEY_DISCOVERY_PLATFORM", "", "The platform in discovery packets, when it differs."),
    ], note="Keep these stable once adopted: a new MAC or device ID is a new AI Key to Protect. "
            "There is no guid setting: Protect looks up the product guid by sysid, so "
            "DIYKEY_GUID or a guid line in diykey.cfg is ignored.",
        notes={DOCKER: "In Docker the MAC and device ID come from .env (compose variables)."}),
    section("Network", [
        key("DIYKEY_BIND_IP", "192.0.2.18", "The instance's own address.", runtimes=(LINUX, MACOS),
            active=(MACOS,)),
        key("DIYKEY_ADVERTISE_IP", "", "The address to tell Protect, when it isn't the bound one "
            "(NAT or port forwarding). Only what is reported changes."),
        key("DIYKEY_PARENT_IFACE", "eth0", "Linux macvlan instances: the host interface they sit on.",
            runtimes=(LINUX,)),
        key("DIYKEY_NETWORK_MODE", "dhcp", "Linux instances: dhcp or static.", runtimes=(LINUX,)),
        key("DIYKEY_NETWORK_IP", "", "Linux instances with static mode: the address.", runtimes=(LINUX,)),
        key("DIYKEY_NETWORK_GATEWAY", "", "Linux instances with static mode: the gateway.", runtimes=(LINUX,)),
    ], notes={MACOS: "Add the address first: sudo ifconfig en0 alias 192.0.2.18 255.255.255.255"}),
    section("Protect console", [
        key("DIYKEY_CONSOLE_HOST", "192.0.2.1", "For tokenless reconnect and the PostgreSQL access rule.",
            active=(LINUX, MACOS)),
        key("DIYKEY_CONSOLE_PORT", "7442", "The console's ucp4 port."),
    ], notes={DOCKER: "In Docker the console address comes from .env."}),
    section("PostgreSQL", [
        key("DIYKEY_PG_BIN", "/opt/homebrew/opt/postgresql@17/bin", "PostgreSQL 17 with pgvector from Homebrew.",
            runtimes=(MACOS,)),
        key("DIYKEY_PG", "1", "0 runs the key without its own PostgreSQL (search results are lost).",
            runtimes=(MACOS,)),
        key("DIYKEY_PG_USER", "postgres", "The OS user that can ALTER ROLE when the key runs as root.",
            runtimes=(LINUX,)),
        key("DIYKEY_PG_HBA_SYNC", "1", "0 leaves pg_hba.conf's console rule alone on connect (checks still run)."),
    ], notes={MACOS: "deploy/macos/pg_init.sh creates the instance's pg/ folder.",
              DOCKER: "In Docker the database is the postgres service in compose.yaml."}),
    section("Logging", [
        key("DIYKEY_DEBUG", "false", active=RUNTIMES),
        key("DIYKEY_DEBUG_LOGGERS", "diykey.lpr", "Debug for only these loggers (comma list). Keep any note "
            "on its own line: systemd's EnvironmentFile does not strip an inline comment."),
        key("DIYKEY_LOG_MAX_MB", "50", "Log rotation, read at start: size in MB.", runtimes=(MACOS,)),
        key("DIYKEY_LOG_KEEP", "5", "Rotated log files kept.", runtimes=(MACOS,)),
    ]),
    section("Firmware", [
        key("DIYKEY_FW_VERSION", "2.2.8", "Unset, a new instance starts on the latest AI Key release (asked "
            "from Ubiquiti's firmware server once; 2.2.8 when offline) and keeps it in the state folder's "
            "fw_version.json, which Protect's updates then move. Set it before the first start to choose."),
        key("DIYKEY_DISCOVERY_FW_VERSION", "aikey.rk3588.v2.2.8.0.emu.260901.0000",
            "The full version string in discovery packets."),
        key("DIYKEY_FW_LOOKUP", "1", "0 skips the release lookup (offline installs)."),
        key("DIYKEY_FW_DOWNLOAD", "1", "0 acknowledges Protect's firmware update without keeping the file.",
            values={DOCKER: "0"}, active=(DOCKER,)),
        key("DIYKEY_FW_DIR", "~/.diy-key/firmware", "Where offered firmware is kept.", runtimes=(LINUX, MACOS)),
        key("DIYKEY_FAKE_UPDATE_S", "15", "How long the simulated install takes, in seconds."),
    ]),
    section("Web console", [
        key("DIYKEY_WEBUI", "1", "0 turns the local web console off."),
        key("DIYKEY_WEBUI_PORT", "8091", "Set a different port for each instance on one host."),
        key("DIYKEY_WEBUI_BIND", "127.0.0.1", "In Docker, the key's own address to reach it from the LAN.",
            values={DOCKER: "192.0.2.10"}),
        key("DIYKEY_WEBUI_ALLOW_REMOTE", "1", "Needed for any address but loopback. No TLS: prefer an SSH tunnel."),
        key("DIYKEY_WEBUI_TOKEN", "", "Changing settings needs it; default: the state folder's webui-token."),
        key("DIYKEY_WEBUI_HOSTS", "diykey.lan", "Extra Host names; IP addresses and localhost always work."),
        key("DIYKEY_ENV_FILE", "", "The settings file the console writes, when not the runtime's usual one.",
            runtimes=(LINUX, MACOS)),
        key("DIYKEY_UNIT", "", "The systemd unit to restart, when the console can't tell.", runtimes=(LINUX,)),
        key("DIYKEY_MODEL_UPLOAD_MAX", "4G", "The largest model file the console takes (K, M or G)."),
    ], notes={DOCKER: "The container mounts this file at /config/diykey.env, so the console writes the "
                      "file Compose reads; apply with docker compose up -d."}),
    section("Orchestrator", [
        key("DIYKEY_ORCHESTRATOR", "1", "0 turns the reporter off."),
        key("DIYKEY_ORCHESTRATOR_ENDPOINT", "https://orchestrator.example/api/v1/report"),
        key("DIYKEY_ORCHESTRATOR_KEY", "diyo_<id>_<secret>"),
        key("DIYKEY_ORCHESTRATOR_CONTROL_KEY", "diyo_<id>_<secret>",
            "Lets the orchestrator send commands, including changing settings."),
        key("DIYKEY_ORCHESTRATOR_INTERVAL", "30"),
        key("DIYKEY_ORCHESTRATOR_COMMAND_WAIT", "25",
            "Long-poll wait in seconds, 1 to 25; use a client timeout above it."),
        key("DIYKEY_ORCHESTRATOR_CA", "/path/to/orchestrator-ca.pem"),
        key("DIYKEY_ORCHESTRATOR_COMMANDS_ENDPOINT", "", "When commands don't live next to the report URL."),
        key("DIYKEY_ORCHESTRATOR_ALLOW_HTTP", "1", "Plain HTTP to a public address (private ones are allowed)."),
    ], note="The reporter starts by default and idles until configured, in the web console or here. "
            "orchestrator.json, written by the console, takes precedence; keep this file 0600."),
    section("Object tags (recognizeKeyFrames)", [
        key("DIYKEY_RAM_MODEL", "/path/to/yolov9-s-320.onnx", "COCO ONNX detector. Unset: no RAM result. 0/off "
            "also stops offering Recognize Anything and retroactive processing.",
            values={DOCKER: f"{_IMG}/yolov9-s-320.onnx"}, active=(DOCKER,)),
        key("DIYKEY_RAM_DEVICE", "", "rknn runs the .rknn file beside DIYKEY_RAM_MODEL on a "
            "Rockchip NPU; empty uses onnxruntime or OpenVINO.", runtimes=(LINUX,)),
        key("DIYKEY_RAM_PLUS_MODEL", "/path/to/ram_plus.onnx", "Optional second stage: RAM++.",
            values={DOCKER: f"{_IMG}/ram_plus/ram_plus.onnx"}),
        key("DIYKEY_RAM_PLUS_PROVIDER", "coreml", "coreml (default) or cpu.", runtimes=(MACOS,)),
        key("DIYKEY_RAM_PLUS_MAX", "16", "Tags kept per image."),
        key("DIYKEY_RAM_TAGS", "/path/to/ram_tags.csv", "Protect's tag vocabulary, copied from your own console "
            "(/usr/share/unifi-protect/app/fixtures/ram_tags.csv).", values={DOCKER: "/models/ram_tags.csv"}),
        key("DIYKEY_WORD_LINKER", "/path/to/ui_slm_word_linker.json", "Optional: the firmware's word-to-tag "
            "links (vendor data; keep it outside the repository)."),
        key("DIYKEY_TRUST_CLAIMED_TYPE", "0", "1 tags every object crop with the type Protect claims. Default: "
            "with RAM++, only when COCO or RAM++ sees that kind of object."),
        key("DIYKEY_SPECIES_MIN_PX", "160", "Animal crops keep RAM++'s species when the whole frames name it; "
            "without whole frames the crop's short side must reach this many pixels."),
        key("DIYKEY_CLIP_VETO", "0.9", "A claimed animal loses its animal tags when CLIP is this sure it's "
            "something else (0 = off)."),
        key("DIYKEY_SCENE_MEMORY", "1", "Learn per camera what is always in the picture and leave it out of tags "
            "and summaries (needs CLIP, and re-ID for people). Thresholds: DIYKEY_SCENE_* in docs/reference/settings.md."),
    ], notes={DOCKER: "The detector is built into the image; RAM++ only with DIYKEY_WITH_RAM_PLUS=1 in .env."}),
    section("Find Anything (CLIP)", [
        key("DIYKEY_CLIP", "1", "Image and text embeddings for search. AI Key Advanced alarms need DIYKEY_CLIP, "
            "DIYKEY_RAM_MODEL, DIYKEY_RAM_TAGS and DIYKEY_NL_SEARCH all on; the key warns otherwise."),
        key("DIYKEY_CLIP_MODEL", f"{_IMG}/clip", "An OpenVINO IR folder; unset uses open_clip.",
            runtimes=(DOCKER, LINUX), active=(DOCKER,)),
        key("DIYKEY_CLIP_DEVICE", "GPU", "OpenVINO device for the IR (compose.igpu.yaml sets GPU).",
            runtimes=(DOCKER, LINUX)),
        key("DIYKEY_CLIP_FP16", "1", "CLIP in FP16 on MPS/CUDA (~1.1 GB instead of ~2.8 GB).",
            runtimes=(LINUX, MACOS)),
        key("DIYKEY_CLIP_FP16_WEIGHTS", "~/.diy-key/models/clip-ViT-L-14-quickgelu-openai-fp16.safetensors",
            "Written on the first FP16 start (855 MB); restart once after that.", runtimes=(LINUX, MACOS)),
        key("DIYKEY_NL_SEARCH", "1", "The nl-search socket Find Anything uses."),
        key("DIYKEY_CLIP_TAG_BLEND", "0.1", "Tag text blended into each stored object embedding: lifts crops "
            "matching their own tags past Protect's 50 %; 0 = raw CLIP."),
    ], notes={DOCKER: "In the image unless built with DIYKEY_WITH_CLIP=0."}),
    section("Features advertised to Protect", [
        key("DIYKEY_FACE", "0", "Face recognition."),
        key("DIYKEY_LPR", "0", "Licence plates."),
        key("DIYKEY_FACE_ENHANCE", "0", "Face Enhance on the Faces page.", active=(DOCKER,)),
        key("DIYKEY_PERSON_REID", "0", "Stop offering person re-identification."),
    ], note="Everything is on by default, like the firmware; set a key to 0/off to hide that capability. "
            "A capability without its model fails the task it receives, not the device."),
    section("Faces", [
        key("DIYKEY_FACE_DEVICE", "", "Face recognition device: empty uses YuNet + SFace on the CPU; "
            "npu uses RetinaFace on the Rockchip NPU and keeps the 128-d SFace embedder on the CPU. "
            "The NPU path needs rknnlite and RetinaFace_mobile320.rknn in the face model folder.",
            runtimes=(LINUX,)),
        key("DIYKEY_FACE_MODELS", "/path/to/models", "Folder with face_detection_yunet_2023mar.onnx and "
            "face_recognition_sface_2021dec.onnx (default: the package's models/ folder). For the Rockchip "
            "NPU path, also put RetinaFace_mobile320.rknn there."),
        key("DIYKEY_FACE_THRESH", "0.8", "YuNet score floor."),
        key("DIYKEY_FACE_EMBED_MIN_NORM", "7.0", "Drop poor SFace vectors (0 keeps all)."),
        key("DIYKEY_FACE_MASK_CONF", "90", "The fixed mask confidence reported (no mask model)."),
        key("DIYKEY_FACE_MIN_PX", "40", "Narrowest face sent; 40 is the real AI Key's medium level, 64 its high."),
        key("DIYKEY_FACE_MIN_SHARPNESS", "20", "Quality gate: drop a crop below this Laplacian variance (0 = off)."),
        key("DIYKEY_FACE_MAX_ALIGN_RMS", "12", "Quality gate: landmarks may miss the template by this many px on "
            "average; raise it to keep more side views."),
        key("DIYKEY_FACE_MAX_LANDMARK_ERR", "20", "Quality gate: ...and at any one point."),
        key("DIYKEY_FACE_UNALIGNED", "1", "Restore the unaligned resize when YuNet finds no face in Protect's box "
            "(default off: it makes bad Protect clusters)."),
    ]),
    section("Face Enhance", [
        key("DIYKEY_FACE_ENHANCE_MODEL", "/path/to/gfpgan_1.3.onnx", "GFPGAN v1.3 ONNX; unset sends the original "
            "face back.", values={DOCKER: f"{_IMG}/gfpgan/gfpgan_1.3.onnx"}),
        key("DIYKEY_FACE_ENHANCE_SCALE", "2", "Size as a multiple of Protect's crop (1-4; at most 1024 px a side)."),
        key("DIYKEY_FACE_ENHANCE_PROVIDER", "mlprogram", "coreml (default), mlprogram (same pixels as CPU, "
            "~1 GB) or cpu.", runtimes=(MACOS,)),
        key("DIYKEY_IDLE_UNLOAD_MIN", "60", "Free the summary model, the mlx speech model and face enhance "
            "after this many idle minutes; they reload in seconds. Unset keeps them loaded."),
    ], notes={DOCKER: "In the image only when built with DIYKEY_WITH_FACE_ENHANCE=1: then drop "
                      "DIYKEY_FACE_ENHANCE=0 above and uncomment the model."}),
    section("Licence plates", [
        key("DIYKEY_LPR_THRESH", "0.5", "Plate-detector score floor."),
        key("DIYKEY_LPR_MIN_PX", "60", "Narrowest plate read, in px."),
        key("DIYKEY_LPR_OCR_MODEL", "cct-s-v2-global-model", "A fast-plate-ocr model name or a local model "
            "folder (docs/reference/models.md).", values={DOCKER: "/models/<folder>"}),
        key("DIYKEY_LPR_DETECTOR_MODEL", "yolo-v9-t-384-license-plate-end2end"),
        key("DIYKEY_LPR_OCR_MIN", "0.4", "A plate is dropped when its least certain character reads under this."),
        key("DIYKEY_LPR_FUSION", "0", "1 combines every frame of a vehicle into one plate and checks European "
            "plate formats: fewer wrong plates."),
        key("DIYKEY_LPR_FUSION_MIN_PX", "24", "Narrowest plate used across frames, in px; small plates count "
            "for less."),
        key("DIYKEY_LPR_FUSION_FRAMES", "6", "With fusion: extra frames read per vehicle, the sharpest while it "
            "is close; 0 reads only Protect's frames."),
        key("DIYKEY_LPR_KNOWN", "1", "With fusion: a read one unsure character away from a plate sent often is "
            "sent as that plate; 0 turns this off."),
        key("DIYKEY_LPR_COOLDOWN_MIN", "60", "With fusion: minutes before the same plate at the same spot on a "
            "camera is sent again (parked cars); 0 sends every read."),
    ]),
    section("AI Summary and Deep Understanding", [
        key("DIYKEY_VLM", "mlx", "mlx, transformers, openai or cloud. Unset still advertises AI Summary with no "
            "model; off/0 hides it.", values={DOCKER: "off", LINUX: "openai"}, active=(DOCKER,), local_only=True),
        key("DIYKEY_VLM_MODEL", "mlx-community/<SmolVLM2 or Qwen3-VL-2B repo>", "An mlx-community repo for mlx, "
            "a local folder for transformers, the server's model name for openai."),
        key("DIYKEY_VLM_URL", "http://127.0.0.1:8000/v3/chat/completions", "openai: the full chat-completions URL. "
            "Plain http:// only for a host on your own network.", local_only=True),
        key("DIYKEY_VLM_API_KEY", "", "openai: bearer token (stored 0600 in this file).", local_only=True),
        key("DIYKEY_VLM_TIMEOUT", "14", "openai: seconds one summary request may take."),
        key("DIYKEY_VLM_QUEUE", "0", "0 writes summaries on the main task worker (default: own queue)."),
        key("DIYKEY_VLM_EVENT_CONTEXT", "0", "0 summarises the whole frame like the firmware (default: a crop "
            "around the object that triggered the event)."),
        key("DIYKEY_VLM_VEHICLE_DETAIL", "1", "Keep vehicle brand/model/year labels: only for a VLM that reads "
            "them reliably."),
        key("DIYKEY_ALLOW_ROOT_MODEL_CODE", "1", "transformers as root: allow the model's own code to run "
            "(refused by default, because the model folder is user-writable).", runtimes=(LINUX, MACOS)),
        key("DIYKEY_DEEP_MODE", "1", "Advertise Deep Understanding (needs DIYKEY_VLM): Protect then switches RAM "
            "off on this key and sends describe tasks instead."),
        key("DIYKEY_DESCRIBE_ATTRS", "1", "Answer Protect's own describe prompts with the VLM."),
        key("DIYKEY_VLM_ATTR_TIMEOUT", "20", "Seconds one describe-prompt request may take."),
        key("DIYKEY_DESCRIBE_DEADLINE_S", "170", "Seconds a description may take from when Protect asked "
            "(10-1800; keep it under 180, where Protect gives up)."),
    ], notes={DOCKER: "No VLM in the image: with DIYKEY_VLM=off the AI Summary is hidden rather than "
                      "advertised. compose.vlm.yaml adds one (docs/how-to/docker.md)."}),
    section("Deep Analysis search", [
        key("DIYKEY_E5_MODEL", "~/.diy-key/models/multilingual-e5-small", "multilingual-e5-small, for searches "
            "and each description."),
        key("DIYKEY_E5_DEVICE", "GPU", runtimes=(DOCKER, LINUX)),
        key("DIYKEY_RERANK_MODEL", "~/.diy-key/models/ms-marco-MiniLM-L6-v2", "The cross-encoder Protect's "
            "rerank() calls on 127.0.0.1:8123."),
        key("DIYKEY_RERANK_DEVICE", "GPU", runtimes=(DOCKER, LINUX)),
        key("DIYKEY_RERANK_MIDPOINT", "", "Logit mapped to 50 %, for a reranker the key has no calibration for."),
        key("DIYKEY_RERANK_TEMPERATURE", "", "Logit scale for the same (above 0)."),
        key("DIYKEY_DESC_EMBED", "0", "0 keeps e5 vectors off descriptions."),
    ], note="Folders from tools/fetch/fetch-session-search.sh; PostgreSQL also needs search extensions "
            "(docs/reference/models.md).",
        notes={DOCKER: "On with compose.session-search.yaml, which sets the two model folders."}),
    section("Speech to text", [
        key("DIYKEY_STT", "openai", "openai sends each speech event's audio to a Whisper server with an "
            "OpenAI-compatible endpoint; mlx runs Whisper in the key on Apple Silicon (needs mlx-audio, which "
            "mlx-vlm brings). It writes what people say near the cameras into the console's database.",
            values={MACOS: "mlx"}, local_only=True),
        key("DIYKEY_STT_URL", "http://127.0.0.1:8001/v3/audio/transcriptions", "openai: the transcription URL. "
            "Plain http:// only for a host on your own network.", local_only=True),
        key("DIYKEY_STT_MODEL", "whisper", "openai: the name the server expects. mlx: an mlx-community whisper-*-asr "
            "repo, downloaded on first use, or a folder; unset = whisper-small.",
            values={MACOS: "mlx-community/whisper-small-asr-fp16"}),
        key("DIYKEY_STT_API_KEY", "", "Bearer token (stored 0600 in this file).", local_only=True),
        key("DIYKEY_STT_CAMERAS", "<camera id>,<camera id>", "Only these cameras (Protect's ids); others are "
            "refused before any audio is fetched. Empty means every camera.", local_only=True),
        key("DIYKEY_STT_LANGUAGE", "en", "Fixed language; unset = detected."),
    ], note="Off by default.", notes={DOCKER: "On only with compose.stt.yaml."}),
    section("Person re-ID", [
        key("DIYKEY_REID_MODEL", "~/.diy-key/models/reid/osnet_ain_x1_0_msmt17.onnx", "OSNet-AIN x1.0 MSMT17: "
            "the ONNX export (onnxruntime, no torch) or the .pth checkpoint (torch).",
            values={DOCKER: f"{_IMG}/reid/osnet_ain_x1_0_msmt17.onnx"}, active=(DOCKER,)),
        key("DIYKEY_REID_DEVICE", "GPU", "With the .onnx: OpenVINO on an Intel GPU (or CPU-OV); unset = "
            "onnxruntime on the CPU."),
    ]),
    section("Package detection", [
        key("DIYKEY_PACKAGE_MODEL", "~/.diy-key/models/package/owlv2-package.onnx", "From "
            "tools/model_export/export_owlv2.py.", values={DOCKER: f"{_IMG}/package/owlv2-package.onnx"}),
        key("DIYKEY_PACKAGE_CAMERAS", "<camera id>,<camera id>", "Off for every camera unless listed."),
        key("DIYKEY_PACKAGE_MIN", "0.25", "Detector score a parcel needs (0.1 more without RAM++)."),
        key("DIYKEY_PACKAGE_FRAMES", "2", "How many of the event's last key frames are searched."),
        key("DIYKEY_PACKAGE_DEVICE", "CPU-OV", "CPU-OV or GPU (OpenVINO), or CPU; unset "
            "= the Apple GPU through Core ML on a Mac, onnxruntime on the CPU elsewhere."),
    ], note="Parcels left in view of the listed cameras become package detections on their events, once "
            "per delivery. Not Protect's own Package detection.",
        notes={DOCKER: "In the image only when built with DIYKEY_WITH_PACKAGE=1."}),
    section("Devices", [
        key("DIYKEY_ACCEL", "openvino", "openvino: models may run on an Intel GPU or NPU.", runtimes=(DOCKER, LINUX)),
        key("DIYKEY_OPENVINO_DEVICE", "GPU", "The device for features left on auto.", runtimes=(DOCKER, LINUX)),
        key("DIYKEY_TORCH_THREADS", "8", "Threads for CLIP, torch re-ID, face enhance and the transformers VLM "
            "(default: cores, at most 8)."),
    ]),
    section("Inference", [
        key("DIYKEY_MODELD_MODE", "auto", "auto discovers an existing inference daemon and uses it; "
            "local starts one in this key; remote uses DIYKEY_MODELD_URL; off disables sharing. "
            "DIYKEY_MODELD=0 is the old off switch."),
        key("DIYKEY_MODELD_URL", "", "Remote inference daemon URL, only with mode remote."),
        key("DIYKEY_MODELD_TOKEN", "", "Bearer token for the remote inference daemon."),
        key("DIYKEY_FACE_MODE", "local", "remote sends face crops to the shared /faces endpoint; "
            "local keeps YuNet/SFace in the key."),
        key("DIYKEY_FACE_MODELD_URL", "", "Face endpoint URL; blank uses DIYKEY_MODELD_URL."),
        key("DIYKEY_FACE_MODELD_TOKEN", "", "Face endpoint token; blank uses DIYKEY_MODELD_TOKEN."),
        key("DIYKEY_LPR_MODE", "local", "remote sends plate crops to the shared /lpr endpoint; "
            "local keeps fast-alpr in the key."),
        key("DIYKEY_LPR_MODELD_URL", "", "Plate endpoint URL; blank uses DIYKEY_MODELD_URL."),
        key("DIYKEY_LPR_MODELD_TOKEN", "", "Plate endpoint token; blank uses DIYKEY_MODELD_TOKEN."),
        key("DIYKEY_MODELD_FALLBACK", "", "Set to local to load the local detector when remote "
            "inference is unavailable. Default: wait for the shared daemon."),
        key("DIYKEY_FACE_FALLBACK", "", "Set to local to load the local face models when the "
            "shared face endpoint is unavailable. Default: wait for it."),
        key("DIYKEY_LPR_FALLBACK", "", "Set to local to load the local plate models when the "
            "shared LPR endpoint is unavailable. Default: wait for it."),
    ], note="The shared daemon serves the object detector plus optional face and LPR endpoints. "
            "The orchestrator manages shared endpoints and fallback choices; RAM++, CLIP, re-ID "
            "and the other key-only models stay in the key."),
    section("Task queue", [
        key("DIYKEY_TASK_WORKERS", "1", "Events worked on at the same time."),
        key("DIYKEY_TASK_QUEUE_MAX", "200", "Tasks queued at most (full = drop)."),
        key("DIYKEY_TASK_DROP_AGE_S", "900", "Seconds a task may wait."),
        key("DIYKEY_PREFETCH_WORKERS", "2", "Clips downloaded while earlier events are worked on (0 = off)."),
        key("DIYKEY_TIMESYNC_S", "60", "ucp4 time-sync poll interval, in seconds."),
        key("DIYKEY_PSQL_BUDGET_GB", "16", "Used database space that counts as full (Protect trims search rows "
            "at 80 %). Default: a quarter of the disk, at most 32. 0 turns it off."),
    ]),
]

# Scene-memory thresholds, read as DIYKEY_SCENE_<KIND>_<NAME> and DIYKEY_SCENE_<NAME>.
SCENE_NOTE = ("DIYKEY_SCENE_VEHICLE_*, DIYKEY_SCENE_ANIMAL_*, DIYKEY_SCENE_PERSON_*: _EVENTS (3), _MINUTES "
              "(vehicle 30, others 10), _IOU (0.6, 0.2), _SIM (0.85, animal 0.75, person 0.7); animal and person "
              "also _SCORE (0.7, 0.6) and _EXPIRE_MINUTES (60, 15). DIYKEY_SCENE_FIXTURE_DAYS (7), "
              "_FIXTURE_EVENTS (7), _FIXTURE_IOU (0.6), _MISSING_EVENTS (2), _TRIGGER_OVERLAP (0.3), "
              "_APPEARANCE_WEIGHT (0.75), _KEEP_DAYS (3).")
SCENE_PREFIX = "DIYKEY_SCENE_"

KEYS = {k["name"]: k for s in SECTIONS for k in s["keys"]}
LOCAL_ONLY = frozenset(n for n, k in KEYS.items() if k["local_only"])
