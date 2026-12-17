<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# DIY-Key on macOS

How to build, configure and run DIY-Key as an AI Key on a Mac with UniFi Protect 7.4.114. One
Mac can run several instances; each is an AI Key with its own IP address, identity, state and
PostgreSQL.

## Quick start

The key needs its own address on the console's LAN, added to the Mac's network interface as an
alias. Pick a free address outside your router's DHCP pool first.

> [!NOTE]
> These steps haven't been run on 2.0 yet. If something differs, please open an issue.

```bash
brew install postgresql@17 pgvector ffmpeg python@3.13
git clone https://github.com/hutchx86/diy-key && cd diy-key
python3.13 -m venv venv && venv/bin/pip install -c deploy/constraints.txt -e ".[lpr]"
mkdir -p ~/.diy-key/main && install -m 600 deploy/macos/diykey.env.example ~/.diy-key/main/diykey.env
uuidgen | tr A-Z a-z                      # the key's device ID
```

Then set the network and identity in `~/.diy-key/main/diykey.env`:

```bash
DIYKEY_IFACE=en0                          # the Mac's network card on the console's LAN
DIYKEY_BIND_IP=192.0.2.18                 # the key's address: free, outside the DHCP pool
DIYKEY_CONSOLE_HOST=192.0.2.1             # your Protect console
DIYKEY_MAC=FCECDA000001                   # unique on the LAN; keep it once adopted
DIYKEY_DEVICE_ID=                         # paste the uuidgen output
```

Add the address, create the key's database and start it, then click **Adopt** on the `AI Key`
device in Protect:

```bash
sudo ifconfig en0 alias 192.0.2.18 255.255.255.255
DIYKEY_INSTANCE=main deploy/macos/pg_init.sh
DIYKEY_INSTANCE=main deploy/macos/service.sh   # logs: ~/.diy-key/main/logs/diykey.log, "WSS CONNECTED" once adopted
```

Then switch the AI features on for your cameras in Protect: object indexing, face recognition,
licence plates, AI Summary, speech to text. [features.md](../reference/features.md) says where for each one.

Object tags need a detector model (`DIYKEY_RAM_MODEL`, see [Prerequisites](#prerequisites)). To
keep the key running across reboots, see [Run](#run).

## What it does

| Protect feature | DIY-Key | Notes |
|---|---|---|
| Adoption, settings sync, firmware state | ✅ | `getInfo` advertises the AI Key feature flags (person re-ID, face, LPR, RAM, …) |
| Basic Understanding (`recognizeKeyFrames`) | ✅ | Clip fetched as MP4, frames tagged by a COCO ONNX detector, per-object CLIP embeddings |
| Retroactive processing | ✅ | Image tasks (`multipleImages`); one-shot per adoption |
| Find Anything (typed search) | ✅ | The AI Key's nl-search WebSocket; CLIP ViT-L/14 text/image embeddings |
| Firmware update | Simulated | Real file stored, version pinned, nothing installed |
| Face / LPR / face enhancement / VLM descriptions | ✅ (models needed) | See [settings.md](../reference/settings.md); each needs its model, and the VLM its `DIYKEY_VLM` backend |
| Speech-to-text | ✅ | Off by default; `DIYKEY_STT=mlx` runs Whisper in the key, see [Speech to text](#speech-to-text) |

## Prerequisites

```bash
brew install postgresql@17 pgvector ffmpeg python@3.13
```

- A COCO object detector exported to ONNX in the Ultralytics anchor-free layout
  (`[1, 84, N]` output), e.g. Frigate's `yolov9-s-320.onnx`; `tools/model_export/` builds it
  (and the optional RAM++ model).
- Optional, for Find Anything: ~2 GB of disk for torch and the CLIP ViT-L/14 weights (downloaded
  from Hugging Face on first use).
- Optional, for query tags: Protect's `app/fixtures/ram_tags.csv` from your console's Protect
  install (`/usr/share/unifi-protect/app/fixtures/ram_tags.csv`).

## Build

From the repository root:

```bash
python3.13 -m venv venv
venv/bin/pip install -c deploy/constraints.txt -e ".[lpr]"
# Add the extras you use, e.g. ".[lpr,clip]": clip (Find Anything, torch), clip-openvino,
# vlm (DIYKEY_VLM=transformers), openvino.
PYTHONDONTWRITEBYTECODE=1 venv/bin/python -m unittest discover -s diykey/tests -t .   # tests that need a model skip if it isn't installed
```

The service scripts run `venv/bin/python` from the repository root, so keep the venv there. The
install is editable: after a `git pull`, touching `restart` is enough unless `pyproject.toml`
changed.

## Configure an instance

Everything for instance `<name>` lives in `~/.diy-key/<name>/` (see `deploy/macos/paths.sh`):

```
diykey.env        settings (DIYKEY_* only)
state/            adopt state, server.crt/key (pinned by Protect), fw_version.json, clips/
pg/               the instance's PostgreSQL cluster
logs/             diykey.log (rotated), postgres.log
restart           touch to restart DIY-Key
```

1. **Pick a free IP** on the console's network and add it to the interface (not persistent):
   ```bash
   sudo ifconfig en0 alias 192.0.2.18 255.255.255.255
   ```
2. **Write `~/.diy-key/<name>/diykey.env`** from `deploy/macos/diykey.env.example`: a new MAC
   (`FCECDA` + 6 random hex digits), device ID (`uuidgen | tr A-Z a-z`), the bind IP and
   the console address. Keep the identity fixed once adopted.
3. **Create the instance's PostgreSQL** (listens on the bind IP, admits only the console over SSL;
   each ucp4 connect moves that rule to the console being connected to, so a console that moves or
   re-adopts the key still gets in):
   ```bash
   DIYKEY_INSTANCE=<name> deploy/macos/pg_init.sh
   ```

### Settings (`diykey.env`)

`deploy/macos/diykey.env.example` lists every setting the key reads, with a short note on each;
[settings.md](../reference/settings.md) has the same list as a reference, with the notes that differ by
runtime. What matters on a Mac:

- **Identity and address.** `DIYKEY_IFACE`, `DIYKEY_MAC`, `DIYKEY_DEVICE_ID` and
  `DIYKEY_BIND_IP` are required. The bind IP carries the listeners, outbound ucp4 and nl-search,
  and PostgreSQL. `DIYKEY_CONSOLE_HOST` is only the starting PostgreSQL rule: the rule follows
  the adopted console after that.
- **PostgreSQL.** `DIYKEY_PG_BIN` is Homebrew's `postgresql@17` bin folder; `DIYKEY_PG=0` runs
  without the instance's PostgreSQL (search results are lost).
- **AI Summary.** `DIYKEY_VLM=mlx` runs the model on the Apple GPU with `DIYKEY_VLM_MODEL` set to
  an mlx-community repo; it needs `venv/bin/pip install mlx-vlm` (tested with 0.7.12).
  `transformers` (the `vlm` extra) and `openai` (a VLM server) work too.
- **Speech to text.** `DIYKEY_STT=mlx` runs Whisper on the Apple GPU, see
  [Speech to text](#speech-to-text).
- **Person re-ID.** `DIYKEY_REID_MODEL` can be the `.pth` checkpoint, which runs with torch on
  the Apple GPU (the `clip` extra brings torch), or the `.onnx` from
  `tools/model_export/export_osnet.py`, which runs with onnxruntime on the CPU.
- **Reranker.** With several instances on one Mac, the first to start serves
  `DIYKEY_RERANK_MODEL` on `127.0.0.1:8123` for all of them.
- **Firmware.** Offered firmware is kept in `~/.diy-key/firmware` unless `DIYKEY_FW_DIR` says
  otherwise.

AI Key Advanced alarms (Alarm Manager rules with a natural-language sentence and a threshold) need
`DIYKEY_CLIP=1`, `DIYKEY_RAM_MODEL`, `DIYKEY_RAM_TAGS` and the nl-search connection; startup logs
one warning naming whatever is missing. Protect parses a rule's sentence once (at first use) and
caches the result (tags and text embedding) on the rule; a rule saved while these were missing may
keep an empty tag list and never fire, so recreate it after fixing them.

Scene memory (`DIYKEY_SCENE_MEMORY=1`) keeps `state/scene_memory/<camera>.json`. It needs
`DIYKEY_CLIP=1` for vehicles and animals and `DIYKEY_REID_MODEL` for people. It learns only from
frames at events, so a change is noticed at the next event, and a moved camera resets what it has
learned, reporting the old objects as gone once. People are never removed from tags, however long
they stay. A fixture (7 days unchanged) is ignored and dropped silently, so a car parked that long
no longer gets a "has moved" sentence. Delete a camera's file to start it over.

## Run

```bash
DIYKEY_INSTANCE=<name> deploy/macos/service.sh       # in a terminal; Ctrl-C stops it and its PostgreSQL
touch ~/.diy-key/<name>/restart                        # restart with new code/settings
tail -f ~/.diy-key/<name>/logs/diykey.log
```

The service refuses to start until the bind IP is on the interface, starts the instance's
PostgreSQL, restarts DIY-Key if it exits, and exports the PostgreSQL socket so Protect's rotated
database password is applied. Then click **Adopt** on the AI Key in Protect.

That run lasts as long as its terminal. To keep an instance running, across reboots too, install
it as a root launchd daemon, which also adds the bind IP and starts PostgreSQL (as the owner of
`pg/`, since PostgreSQL refuses root). Stop any terminal run first:

```bash
sudo DIYKEY_INSTANCE=<name> deploy/macos/launchd.sh install
DIYKEY_INSTANCE=<name> deploy/macos/launchd.sh status
```

`touch ~/.diy-key/<name>/restart` still works without sudo; the script's header lists the rest.

The daemon runs as root, but its code, venv and `diykey.env` are in your own checkout and home
folder, so anything that can write there as your user can run code as root at the next restart.
This is a known trade-off of running from a checkout. Keep the checkout and `~/.diy-key/`
writable only by you, or run the key from a separate macOS account.

The scripts used to be in `scripts/`. `scripts/diykey_service.sh` and `scripts/macos_launchd.sh`
stay as small wrappers that run the new ones, so a daemon installed before the move keeps
starting. Running `install` again points it at `deploy/macos/service.sh`.

## Speech to text

When a camera hears someone speaking, Protect asks the key to transcribe it and shows the text
with the event. On Apple Silicon the key runs Whisper itself, on the Apple GPU, so the audio stays
on the Mac.

**Privacy.** This writes what people say near your cameras into the console's database, where
anyone who can see the events can read it. List the cameras that may be transcribed in
`DIYKEY_STT_CAMERAS`; the key refuses the others before it fetches any audio.

**Turn it on.** It needs mlx-audio (tested with 0.6.4). `mlx-vlm`, for AI Summary, already brings
it; without that:

```bash
venv/bin/pip install mlx-audio
```

Then in `~/.diy-key/<name>/diykey.env`:

```bash
DIYKEY_STT=mlx
DIYKEY_STT_CAMERAS=<camera id>,<camera id>
```

and `touch ~/.diy-key/<name>/restart`. The first start downloads the model from Hugging Face. The
key's log shows `STT warm-up took ...`. Protect shows its Speech to Text setting once the key
advertises it; turn it on there for the same cameras. `DIYKEY_STT_LANGUAGE` fixes the language;
without it Whisper detects it.

**Which model.** Set it in `DIYKEY_STT_MODEL`.

| Model | Use it when | Download | Memory |
|---|---|---|---|
| `mlx-community/whisper-small-asr-fp16` (default) | the Mac has 16 GB and runs the other models too | 490 MB | about 1.4 GB |
| `mlx-community/whisper-large-v3-turbo-asr-fp16` | there is memory to spare: a larger model, about three times as slow | 1.6 GB | about 2.3 GB |

Other mlx-community Whisper repos work when their name has `-asr-` in it; the plain `-mlx` ones
lack the tokenizer. `DIYKEY_IDLE_UNLOAD_MIN` frees the model's memory when no one has spoken for a
while. Whisper can write words that were never said, such as "Thank you.", when there is only
noise.

To use a server instead, set `DIYKEY_STT=openai`, `DIYKEY_STT_URL` and `DIYKEY_STT_MODEL`.

## Local web UI

The console runs with the instance on `127.0.0.1:8091` by default. It writes
`~/.diy-key/<name>/diykey.env` and **Save and restart** touches
`~/.diy-key/<name>/restart`, which the wrapper watches; there is no privileged call. Logs come
from `~/.diy-key/<name>/logs/diykey.log`. Set `DIYKEY_WEBUI_BIND=<address>` and
`DIYKEY_WEBUI_ALLOW_REMOTE=1` in that env file to reach it from the LAN. See
[`webui.md`](webui.md).

## Check it works

- `logs/diykey.log`: `WSS CONNECTED`, `nl-search connected to wss://<console>:7443/wss/nl-search/v1`,
  and per event `clip for event …`, `event …: <description>`, `POST …/recognize-anything -> 200`.
- Search rows: `psql -h ~/.diy-key/<name>/pg -d unifi-protect -c 'select count(*) from "ramDetections"'`.
- Find Anything: `NL_PARSE '<query>' -> tags … types … embed 768` in the log. Protect caches each
  query's reply for 5 minutes (every repeat resets it), so use new wording after a change.
- On the console: `/srv/unifi-protect/logs/aiprocessors.log`, `aiprocessors.db.log`, `ds.log`.

## Move to another Mac

**New pairing** (a fresh AI Key on the console; e.g. moving to a replacement Mac):

1. In Protect, **Unadopt/Forget** the old AI Key while it is still online, then stop the old
   service (Ctrl-C in its terminal stops DIY-Key and its PostgreSQL). Nothing in
   `~/.diy-key/<name>/` needs to come along: a new pairing gets a new identity, cert and database.
2. On the new Mac: clone, check out `main`, install the prerequisites and build (above).
3. Copy the files that are not in the repo (vendor material or weights, never committed):
   - the detector ONNX (e.g. `yolov9-s-320.onnx`) → path in `DIYKEY_RAM_MODEL`;
   - Protect's `ram_tags.csv` → path in `DIYKEY_RAM_TAGS`;
   - optional: `~/.diy-key/firmware/` (only to skip re-downloading offered firmware);
   - the CLIP weights download again on first use (or copy `~/.cache/huggingface/hub/`).
4. Configure an instance (above) with a **new** MAC, device ID and a free IP; don't reuse
   the old identity, or the console may treat it as the old, pinned device.
5. Run, then adopt in Protect. Retroactive processing starts again for the new AI Key record.

**Same identity** (keep the adoption): stop the old instance, copy all of `~/.diy-key/<name>/`
(`state/` holds the cert Protect pinned, `pg/` the database Protect migrated), keep
`DIYKEY_BIND_IP` (Protect remembers the address) or update it in Protect, and fix the paths in
`diykey.env`.

## Notes

- Firmware Protect offers is kept in `~/.diy-key/firmware` with its md5; never commit vendor
  firmware. `<aikey-fw>/fetch.sh` (outside the repo) fetches any version from
  `fw-update.ui.com` the way Protect does.
- Package detection runs on the Apple GPU through Core ML. Its first load takes a minute or two
  and keeps a 1.6 GB compiled copy in `.coreml_cache` beside the model; later loads take seconds.
  `DIYKEY_PACKAGE_DEVICE=CPU` keeps it on the CPU, where each frame takes several times longer.
- Deep Analysis search is supported in Docker only. Protect also needs VectorChord-bm25,
  pg_tokenizer and PL/Python in the instance's PostgreSQL, plus the e5 `tokenizer.json` at
  `/usr/local/lib/e5-small/`. The two extensions have no macOS builds; building them from
  source (Rust, cargo-pgrx) against Homebrew's `postgresql@17` is untested. Without them,
  setting `DIYKEY_E5_MODEL` and `DIYKEY_RERANK_MODEL` changes nothing you can see.
- PostgreSQL statement logging may be on for debugging:
  `psql -h ~/.diy-key/<name>/pg -d postgres -c "ALTER SYSTEM RESET log_statement" -c "SELECT pg_reload_conf()"`.
