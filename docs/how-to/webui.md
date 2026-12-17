<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Local web console

Each instance runs a management console. It shows what the key is doing,
edits `diykey.env`, manages models, and applies settings on Linux, macOS and
Docker. Open it at `http://<host>:8091/` (see [Access](#access)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/web-console-features-dark.png">
  <img src="../images/web-console-features-light.png" width="860" alt="The Features page: each feature with its switch, model and CPU, GPU or NPU choice">
</picture>

The page has four screens: **Overview**, **Activity**, **Features** and
**System**. It follows the browser's light or dark setting until you pick one
with the **Auto** button in the header (Auto, Light, Dark); this browser keeps
the choice. The header shows whether the key is adopted, connected and
reporting, and how many features need a fix. A screen that already shows one of
these leaves it out of the header, and a phone shows only what's wrong.

<img src="../images/web-console-tour.gif" width="720" alt="A tour of the console: Overview, Features and Activity">

## Overview: is it healthy?

- **Needs attention** lists what to fix, each with a button that goes to it: a
  feature that isn't working (opens its row in Features), the key core not
  reporting (read its log or restart it), saved settings the running key doesn't
  have yet, Protect still holding old feature flags (System › Protect link), or
  a model that couldn't be downloaded. When nothing needs you, it isn't shown.
- **Resources**: CPU, GPU, NPU, memory, storage and temperature. A reading the
  key can't take on this host is left out.
- **Last tagging task, by stage**: each stage's time for the last task next to
  the average of recent ones, the time it waited in the queue, and the total.
- **Queue and workers**: tasks waiting, workers busy, on-demand summaries, and
  each queue's counts.
- **Last 24 hours**: tasks recorded per kind, with failures, and a link to
  Activity.

## Activity

- **Tasks**: the newest tasks, newest first, with filters for Object tags,
  AI Summary, Faces, Find Anything, Speech to text, Models (conversions,
  uploads, deletes) and Failed. A filter searches every task the
  key has kept, not only the newest.

Empty counters mean no task has been recorded, not zero traffic on Protect's
side.

## Features

One row per feature, with everything you can change on it:

- **The switch** turns it on or off. Deep Analysis search
  covers Session search and the Reranker, which only work as a pair.
- **The model list** shows the models the key has for that feature. Pick one to
  use it.
- **CPU, GPU, NPU** says where it runs. A dash means that chip can't run the
  feature; click it for the reason. The same buttons in the heading move every
  feature that can. On a Mac the first button is the default, and it names what that
  feature uses there: the CPU, the GPU, or the CPU and Core ML. With Core ML, macOS picks
  the GPU, the Neural Engine or the CPU.
- **Settings** opens under the row. Press Enter or leave a field when you're
  done with it.

A red line under a row says what is wrong and, where the key knows a fix, has a
button that does it.

### Models

Everything about models is in each row's model list:

- **Add a file**: drop it on the row, or choose **Upload a model file**. The key
  takes an `.onnx`, a `.zip` of a model folder, and, for Object tags,
  `ram_tags.csv` from your own console. It opens the file and checks that it fits
  before adding it; a file that doesn't fit isn't kept, and the row says why.
- **Download**: an entry marked Download is fetched and converted by the
  converter, which can take minutes. The row shows the progress.
  Where a licence needs your agreement, the entry says so, and picking it accepts
  it. Without a running converter the row shows how to start it.
- **Delete** removes a model nothing uses. You have six seconds to undo it.
  **Models nothing uses**, below the features, lists them all.
- **Use a path on the key** takes any other file. The key checks it when it next
  starts. For AI Summary and Speech to text, type a model name instead.

An uploaded or downloaded model is chosen for its feature as soon as it's ready.
Built-in models can't be deleted. When the library folder is mounted read-only,
you can pick models but not add or delete them.

### AI Summary with Claude, ChatGPT or another service

AI Summary can ask an AI service instead of your local model. Choose **Claude**,
**ChatGPT** or **Other** on its row. The first time, this opens the step that
connects it; after that, one click switches. **Local** goes back to your own
model.

- **Claude**: create an API key at
  <https://platform.claude.com/keys/api-keys>, paste it and choose **Connect**.
- **ChatGPT**: choose **Continue with ChatGPT**, sign in and allow diy-key in the
  tab that opens. That tab then says it can't connect, which is expected. Copy
  its whole address, come back and paste it. You can use an OpenAI API key
  instead.
- **Other**: enter the address of any OpenAI-compatible service, its key and a
  model. An internet address must start with `https://`.

Then turn on the cameras that may send pictures. None is on at first, and nothing
is sent until you choose one. Each service has its own list.

**What is sent:** a question with one picture from the event, and only from the
cameras you turned on. **What is not:** video, audio, or the names you
gave to cameras and people. The row always says how many cameras send pictures
and to which company.

Other cameras use your local model, and it fills in when the service doesn't
answer or the daily picture limit is reached. With no local model, those events
get no summary. The limit is in Settings, next to today's count.

These choices are saved at once and need no restart. Keys and sign-ins stay on
the key and are never shown again.

### Cameras

Package detection, Speech to text and the AI services each list the cameras the
key has heard from, with when each last sent something. Tick the ones to use.
Protect doesn't tell the key camera names, so an unnamed camera shows as "Camera"
and the end of its ID. **Name** gives it a name, which every list and the Activity
feed then use. **Add a camera by ID** adds one that hasn't sent anything yet.

With no camera chosen, Package detection checks none and Speech to text captions
every camera Protect sends.

## System

- **Services**: the key core, the search database, the model servers and the
  orchestrator. **Logs** opens a log under its row; **Restart** appears where
  the key can restart that service. Where it can't, the row says how to do it on
  the host (for example `docker compose logs -f vlm`). **Settings** opens that
  service's settings under its row:
  - **Key core**: idle unload, task workers, queue limits, clips fetched ahead
    and threads. They apply by themselves, like the settings in Features.
  - **Search database**: the space budget.
  - **Orchestrator**: endpoint, report key, control key, interval and CA bundle,
    with the last report above them. It has its own **Save**, because it is kept
    in `orchestrator.json` in the state folder and needs no restart. **Stop
    reporting** removes the file.
  - **Summary server** and **Speech server**: open their feature in Features,
    where the model and address are chosen.
- **Protect link**: adoption, the console, the AI mode and firmware; the
  feature flags in the key's last getInfo reply, with any flag the running key
  would now send differently; and Protect's AI settings for this key.
- **Settings file**: the runtime, the `diykey.env` path, whether it is writable,
  how changes are applied, and saved settings still waiting for a restart.

## How changes are applied

A change starts a 10-second countdown in a bar at the bottom of the window. Then
the key saves `diykey.env` and restarts once. Another change starts the countdown
again, so several go in together. It waits while you type, have a list open, or a
model is on its way.

- **Undo** on a change takes back that one; **Undo all** takes back everything.
- **Hold** stops the countdown until you press **Apply now**, which skips it.

While the key restarts, the bar shows how many models have loaded. Then it says
what was applied, or which model failed or ended up on another chip than you
chose. You can go on changing things meanwhile; they wait for the restart to
finish. If the key refuses a change, the countdown stops and the bar says why.

Some installs can't restart themselves: a key you started by hand, or a Docker
container without the mounted `diykey.env`. There is no countdown then. The bar
has **Save** where the file can be written, and says what to run afterwards.
Where it can't, use **Copy lines** to copy the exact `diykey.env` lines and put
them in the file yourself.

| Target | File | How it is applied |
|---|---|---|
| Linux systemd | `<state-dir>/diykey.env` (the unit's `EnvironmentFile`) | `systemctl restart <unit>` |
| macOS launchd | `~/.diy-key/<instance>/diykey.env` | touches `~/.diy-key/<instance>/restart`; the wrapper reloads |
| Docker | `/config/diykey.env`, mounted from `deploy/docker/diykey.env` | the key restarts inside its container and reads the file again |
| Standalone | `<state-dir>/diykey.env` | restart the process |

The env writer preserves comments and keys it does not know, keeps one copy of
each key, writes mode `0600`, preserves the file's owner and keeps the newest
five `.bak-<timestamp>` copies. `DIYKEY_ENV_FILE` overrides the path on every
target; `--env-file` does the same for a manual web UI start.

Build-time choices (`DIYKEY_WITH_CLIP`, `DIYKEY_WITH_RAM_PLUS`,
`DIYKEY_WITH_FACE_ENHANCE`, `DIYKEY_WITH_PACKAGE`) are not editable here. They
are Docker build arguments; see [`docker.md`](docker.md).

## The access token

Reading the page needs nothing. Changing anything, restarting and reading logs
need the access token: `DIYKEY_WEBUI_TOKEN`, or the contents of
`<state-dir>/webui-token` (created `0600` on first start).

Before you unlock, the page leaves out what you typed or signed in with: camera
names (cameras show their Protect IDs), the ChatGPT account's email, the
address of another AI service, and the text of Find Anything searches in the
activity list. Everything else is shown. Once the tab is unlocked, the page
shows them too.

A small dialog asks for it at your first change. The token is kept in that
browser tab only (its session storage) and never written into the page. The
open-lock button in the header shows the tab is unlocked; click it to lock the
tab again.

## Endpoints

The local model for AI Summary, and Speech to text, accept any OpenAI-compatible
server. The optional API key is stored in `diykey.env` at mode `0600`, sent as a
bearer token, and never sent back to the browser; its field stays empty and says
whether one is saved. Session search (e5) has no endpoint mode; it reads a local model folder.

The address is checked when you leave its field, with one HTTP request. A 401,
404 or 405 still counts as reachable; a connection failure does not.

## Access

- `DIYKEY_WEBUI_PORT` sets the port (default 8091).
- `DIYKEY_WEBUI_BIND` sets the address (default `127.0.0.1`).
- `DIYKEY_WEBUI_ALLOW_REMOTE=1` is required for a non-loopback bind. There is no
  TLS; use a trusted network or an SSH tunnel.
- `DIYKEY_WEBUI_HOSTS` lists extra `Host` names. IP literals and `localhost`
  always work; other names get 421 to block DNS rebinding.
- `DIYKEY_WEBUI=0` disables the console.

The console's other settings are in [settings.md](../reference/settings.md#web-console).

The token in the page that guards writes changes each time the key starts. The
page fetches the new one by itself; a script has to read it from `/` again.

## Limits

- Status is polled every five seconds; the task feed is kept in a bounded file
  of the newest 600 events.
- Logs need the access token because they can contain camera and person names.
- A key core that doesn't report load results, queue detail or stage times
  leaves those panels blank with a note, and a backend without the model library
  shows a note in its place; the rest of the page still works.

## HTTP endpoints

The page uses these; they are also usable from a script with the same headers.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | instance, metrics, modules, services, activity, models, jobs, attention; full detail with `X-UI-Token` |
| GET | `/api/activity?caps=faces&failed=1&limit=40` | newest-first tasks of those kinds from the whole task file; search text with `X-UI-Token` |
| GET | `/api/logs?name=core&lines=200` | log tail (`core`, `database`, `vlm`, `stt`); needs `X-UI-Token` |
| POST | `/api/env` | `{"values": {...}, "restart": false}` |
| POST | `/api/env/preview` | the same `values`: `{"lines", "effects", "errors"}`; writes nothing |
| POST | `/api/restart` | `{"service": "core"}` |
| POST | `/api/cameras` | `{"id": ..., "name": "Front door"}`; an empty name removes it |
| POST | `/api/cloud` | the AI service, its cameras, model and key, and the daily limit |
| POST | `/api/cloud/models` | `{"service": "claude"}`: its models; sends no picture |
| POST | `/api/cloud/chatgpt/start`, `/finish`, `/signout` | sign in with ChatGPT |
| POST | `/api/unlock` | checks the access token; changes nothing |
| POST | `/api/test` | `{"kind": "vlm"|"stt"|"path"|"database", "value": ...}` |
| POST | `/api/config` | save the diy-orchestrator settings |
| POST | `/api/config/clear` | remove them |
| GET | `/api/models` | the model library, the same as `models` in the status |
| GET | `/api/models/servers` | each model server's model list |
| POST | `/api/models/upload?kind=<kind>&name=<file>` | the file as the raw body |
| POST | `/api/models/delete` | `{"id": ...}` |
| GET | `/api/convert/exporters` | the exporters the converter offers |
| GET | `/api/convert/jobs` | the last conversion jobs |
| POST | `/api/convert` | `{"exporter": ..., "ack": true}` |
| POST | `/api/convert/cancel` | `{"id": ...}` |

Writes need `X-CSRF-Token` from the page's `<meta name="csrf">` and the access
token in `X-UI-Token`. Without a valid `X-UI-Token`, `/api/status` and
`/api/activity` answer with `"redacted": true` and the details in
[The access token](#the-access-token) left empty. The preview needs only `X-CSRF-Token`. A blank secret
field keeps the stored value; JSON `null` clears it. Errors come back as
`{"ok": false, "error": "...", "hint": "..."}` with a 4xx status; `hint`, when
present, is the command to run on the host instead.
