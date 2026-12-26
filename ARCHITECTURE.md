# Architecture

> What each module is for, and what it must not contain. For what the
> application *does*, start at [the documents index](README.md).

Read this before changing anything. It says what each module is for and,
more usefully, what it must *not* contain.

## The one rule

Dependencies point in a single direction:

```
web  →  api  →  gateway  →  operations  →  application  →  services  →  engines  →  hosts
```

Nothing imports upward, and **no service imports another service**. A service
may split its own work into helper files — `runtime/core.py` uses
`runtime/state.py` and `runtime/diagnostics.py` — and those helpers are used by
nobody else.

`application/` sits between `operations.py` and the services: one file per
family of user actions (models on disk, downloads, engine updates, configured
entries).
`operations.py` hands each request to one of them. They may use several
services, which is their job, but never each other.

A layer may skip the ones below it and import further down. The routes, for
instance, read `engines/base.py` for the list of request paths.

Three kinds of file sit outside the line:

- **Shared files** that anything may import: `types.py`, the `config*.py`
  files, `catalog/naming.py`, `events.py`, `budget.py`, `gateway/eviction.py`, `multipart.py`,
  `uploads.py`, and everything in `shared/`: `shared/unexpected.py` (the
  failures each reading expects, and the one line said when another one
  happens), `shared/public_services.py` (the public addresses) and
  `shared/song_names.py` (a YuE2 song's and a window call's names). They hold
  data shapes, rules or arithmetic, and decide nothing about what to do.
- **The image calls** `media/images.py`. They are handed the gateway when the
  application is built, so they sit beside `api/`, above the gateway, and send
  their work through it like any other client. An image or music request is an
  ordinary call: there are no job queues (since 2026-10-25).
- **The isolated runtime adapters** — `audio/`, `speech/`, `music/`, `text/`,
  `images/` and the host they share, `engine_host/`. The manager never imports
  them. An engine starts one as a separate program, with the engine's own
  Python (3.10 or newer), so its heavy libraries never load into the manager.
  They may import only each other's process-side modules listed below and the
  shared `network`, `multipart` and `comfyui_templates` — never a manager
  layer.

### The process side, module by module

What an engine's command line starts (the scripts) and everything they import,
with what each may import from AI-Lab. Nothing else in AI-Lab is loaded in an
engine's process.

| Module | May import from AI-Lab |
|---|---|
| `engine_host.http_host` | `network` |
| `audio.server` (script) | `audio.aligner`, `engine_host.http_host`, `network` |
| `audio.aligner` | — |
| `images.server` (script) | `engine_host.http_host`, `network` |
| `images.comfyui_server` (script) | `comfyui_templates`, `engine_host.http_host`, `network` |
| `speech.server` (script) | `engine_host.http_host`, `network`, `speech.contract`, `speech.higgs_local_backend`, `speech.higgs_playground`, `speech.kokoro_backend`, `speech.qwen`, `speech.voxcpm_backend`, `vendor.kokoro_upstream`, `vendor.voxcpm_upstream` |
| `speech.higgs_server` (script) | `engine_host.http_host`, `network`, `speech.contract`, `speech.higgs_backend` |
| `speech.plain.server` (script) | `engine_host.http_host`, `speech.contract`, `speech.plain.dots_backend`, `speech.plain.fireredtts3_backend`, `speech.plain.neutts_backend`, `speech.plain.omnivoice_backend`, `speech.plain.piper_backend` |
| `speech.higgs_playground` | `multipart`, `network`, `speech.higgs_local_backend` |
| `speech.higgs_backend` | `network`, `speech.contract` |
| `speech.higgs_local_backend` | `speech.batching`, `speech.contract` |
| `speech.kokoro_backend`, `speech.qwen`, `speech.voxcpm_backend`, and the plain ones: `speech.plain.dots_backend`, `speech.plain.fireredtts3_backend`, `speech.plain.neutts_backend`, `speech.plain.omnivoice_backend`, `speech.plain.piper_backend` | `speech.contract` |
| `speech.contract`, `speech.batching` | — |
| `music.servers.<engine>_server` (scripts: comfy, heartmula, mulacover, yue2) | `engine_host.http_host`, `music.backends.<engine>_backend`, `music.bundles`, `music.hosting`, `music.request_fields`, `network` |
| `music.backends.<engine>_backend` | `music.bundles`, `music.request_fields`; `comfy_backend` also `comfyui_templates`, `images.comfyui_server` |
| `music.bundles`, `music.hosting`, `music.request_fields` | — |
| `text.mlxlm_server`, `text.mlxvlm_server` (scripts) | — |
| `network`, `multipart`, `comfyui_templates` (shared with the manager) | — |

No import breaks the rule today. The last ones did: the image calls borrowed
the multipart reader and the uploaded-image check from `api/`, and the music
routes borrowed a song's name check from the YuE2 adapter. They moved to the
shared level (`multipart.py`, `uploads.py`, `shared/song_names.py`), so the
image calls and the web layer import them from below. The adapter keeps its
own copy of the song names (it may import nothing of the manager's); a test
holds the two equal.

The reason is practical rather than doctrinal. When two modules depend on each
other, a change to either can break the other in a way nothing catches until
runtime. With one direction, a break is always downstream of the edit, so
there is exactly one place to look.

## Modules

| Module | Owns | Must not contain |
|---|---|---|
| `hosts/` | Starting and stopping processes, reading the accelerator, saying what this machine supports | Anything about models or engines |
| `hosts/base.py` | The questions every platform must answer, including `statuses` — the same question as `status`, asked about several instances at once | — |
| `hosts/linux.py`, `hosts/darwin.py` | One file per platform: systemd and `nvidia-smi` on Linux, plain child processes and unified memory on macOS | Code for the other platform |
| `hosts/detect.py`, `hosts/command.py`, `hosts/launch.py` | Picking the platform file; running an external command; the `ai-lab-run` launcher a systemd unit calls | Decisions of any kind |
| `engines/` | Per engine: formats read, tasks served, settings offered, command line built, readiness probe, request paths, how many requests at once, memory needed | Process supervision, filesystem scanning |
| `engines/base.py`, `engines/registry.py`, `engines/probe.py` | The interface every engine satisfies and the public request paths; which engines exist (found by scanning the package: an engine is any class with `id`, `display_name` and `plan`, so adding one touches only its own file) and which work on this machine; the readiness question | — |
| `engines/isolated.py`, `engines/text/text_launch.py` | What the engines started through an isolated server script share (`IsolatedEngine`, `ConfiguredEngine`); the sampling settings and command line of the text engines, and the common base of mlx-lm and mlx-vlm | — |
| `engines/text/llamacpp.py`, `engines/text/vllm.py`, `engines/text/mlxlm.py`, `engines/text/mlxvlm.py` | Text models: GGUF anywhere, NVIDIA formats on Linux, Apple's MLX format on a Mac — text only (`mlxlm`) or with pictures (`mlxvlm`) | — |
| `engines/audio/nemo.py`, `engines/audio/onnx.py`, `engines/audio/pyannote.py`, `engines/audio/qwenalign.py`, `engines/audio/mlxwhisper.py` | Transcription, voice detection, speaker diarization, transcript alignment, and Whisper on Apple silicon | — |
| `engines/speech/kokoro.py`, `engines/speech/qwentts.py`, `engines/speech/voxcpm.py`, `engines/speech/higgs.py`, `engines/speech/higgs_local.py` | Speech synthesis. Two Higgs files: one through the SGLang-Omni server, one through the plain transformers port for machines without it | — |
| `engines/speech/_plain.py`, `engines/speech/piper.py`, `engines/speech/omnivoice.py`, `engines/speech/dots.py`, `engines/speech/fireredtts3.py`, `engines/speech/neutts.py` | The plain speech engines (Mac): one `speech/plain/server.py` backend each, no editor page, the model's options as flags, the configured memory reservation, each engine's knobs and ranges in `speech_form` | — |
| `engines/music/heartmula.py`, `engines/music/yue2.py`, `engines/music/mulacover.py`, `engines/music/comfy_music.py` | Music generation | — |
| `engines/images/comfyui.py`, `engines/images/paddleocr.py` | Image workflows and text recognition in images | — |
| `text/` | `mlxlm_server.py`: the launcher for mlx-lm's own server, run in the mlx-lm environment. It keeps `/health` at "not yet" until the weights are in memory, and makes any model name in a request mean the one model loaded. `mlxvlm_server.py`: the same for mlx-vlm, whose requests it adjusts before mlx-vlm reads them — the model name, the shared thinking switch, sampling defaults | Anything the manager imports |
| `audio/` | Isolated adapters: an OpenAI-shaped HTTP server for audio runtimes that ship none (`server.py`), and transcript alignment (`aligner.py`) | Scheduling, configuration, model discovery |
| `speech/` | Isolated adapters for speech synthesis: one HTTP host (`server.py`, and `higgs_server.py` for the Higgs worker), one backend file per engine (`kokoro_backend.py`, `voxcpm_backend.py`, `qwen.py`, `higgs_backend.py`, `higgs_local_backend.py`), the sub-package `plain/` for the plain backends (its own host `server.py`, and `piper_backend.py`, `omnivoice_backend.py`, `dots_backend.py`, `fireredtts3_backend.py`, `neutts_backend.py`), the shared request check and WAV answer (`contract.py`), grouping requests that arrive together into one model pass (`batching.py`), and `higgs_playground.py`, which serves the upstream Higgs playground page from the in-process `higgs_local` model | Anything the manager imports |
| `music/` | Isolated adapters for music: for each engine a host in `music/servers/<engine>_server.py` and a `music/backends/<engine>_backend.py` that does the work (HeartMuLa, YuE2, MuLaCover, ComfyUI). `yue2_web_backend.py` drives YuE2 through its own resident web worker. Shared by them: `request_fields.py` (the request checks and the WAV answer), `bundles.py` (checkpoint and sampling settings), `hosting.py` (command line, stopping, readiness) | Anything the manager imports |
| `images/` | Isolated adapters only: `server.py` for PaddleOCR, `comfyui_server.py`, the bridge to a private ComfyUI | Arbitrary workflow graphs from clients; anything the manager imports |
| `media/` | Image calls by named profile: `images.py` (one call through the gateway, answered with the images) and `image_workflows.py` (filling a profile's workflow and reading the request) | Choosing a model — the gateway does that |
| `engine_host/` | `http_host.py`: the small HTTP hosts every isolated adapter is built on — JSON in and out (`GenerationHost`), or an upload in and JSON out (`UploadHost`), the handler bound to its backend when the server starts. Process side only | Anything of the manager's |
| `comfyui_templates/`, `comfyui_custom_nodes/` | Workflow files for ComfyUI's own editor, one per model, and the ComfyUI extension that loads the entry's workflow into it | Python logic beyond finding the right file |
| `vendor/` | Upstream editors (Kokoro, VoxCPM, SGLang-Omni's Higgs page) copied in with their licences, started by the isolated adapters on the engine's port plus 10000. The Higgs page is used by both Higgs engines | AI-Lab rules — it is vendored code |
| `catalog/core.py` | Finding models on disk and grouping files into complete sets | HTTP, downloads |
| `catalog/capabilities.py` | Reading a model's own files to find out whether it can call tools or read pictures, and remembering the answer | Which engine will run it, and what any setting says |
| `runtime/core.py`, `runtime/checks.py` | Load, unload and swap, with timings and progress events; `Runtime` holds its `StartChecks` (split, refuse what cannot fit, refuse a stranger on the port) and owns every lock | Direct systemctl or nvidia-smi calls — it is handed a host |
| `runtime/state.py`, `runtime/diagnostics.py` | The record of one load or unload; finding the useful line in an engine's noisy log when it fails | — |
| `songs/` | A YuE2 song's files and moving them between AI-Labs: the bundle (`bundles.py`: manifest, tar, checking a received one, the rename into place), a pull through the scheduler door and a put-back (`transfers.py`), this machine's list of songs (`listing.py`), which Studio jobs make a song busy and whether it is removed through the Studio or from the folder (`studio.py`); each refusal names its own HTTP status (`errors.py`). The engine and its folder come in through the `Songs` interface | HTTP routes, window calls |
| `downloads/` | Hugging Face browsing (`huggingface.py`), the download queue (`transfers.py`), and models made of files from several places (`bundles.py`) | Deciding what a model *is* — that is the catalog's rule |
| `settings.py` | Assembling the settings screen from configuration and host | Writing to the accelerator |
| `storage.py` | Files that can be deleted to free space and are not models, chosen by id from a configured list | Model files, or any path the browser sends |
| `builds/core.py` | The engines compiled from source, and a timer that checks upstream for new versions | The build itself |
| `builds/source_build.py`, `builds/source_checkout.py`, `builds/source_compiled.py`, `builds/build_commands.py`, `builds/source_versions.py` | One source checkout: update, compile into a new folder, check it, switch to it. `SourceBuild` holds a `GitCheckout` (the git side, git itself behind `GitCommands`), a `CompiledVersions` (the compiled versions and the `current` link) and a `CommandStream` (the long commands), all given through `BuildTools` and real by default; it alone owns the lock | Choosing when to update |
| `builds/update_watch.py`, `builds/install_log.py`, `builds/package_environments.py`, `disk.py` | What builds and installs share: the timer that checks upstream, the streamed log of a command, the side-by-side environment folders (`EnvironmentFolders`, held by `PackageInstall`, which runs its commands and start check through `InstallTools`), folder sizes and checksums | Deciding anything |
| `shared/public_services.py` | The public addresses (PyPI, Hugging Face, GitHub) read from `shared/public_services.json`; a shared file, read by the installs, the downloads and the change notes | Deciding anything |
| `changes/` | What an update would bring, read before anything is pressed: commits waiting (`fromgit.py`), notes written upstream (`fromgithub.py`), packages that would be replaced (`frompackages.py`), and which of it matters here (`sifting.py`) | Doing the update — it only reads |
| `builds/installs.py` | The engines installed as packages, and a timer that checks for new versions | The install itself |
| `builds/package_install.py` | One package-installed engine: add a version beside the others, check it imports, switch to it, drop one | Compiling anything, or deciding when an old version stops being needed |
| `builds/gitapps.py` | The same for a Python application installed from git, such as ComfyUI: a full checkout and environment beside the working one, then a switch | — |
| `application/instances.py` | Configured entries: create, change, delete, load, unload, restore after a restart | HTTP |
| `application/model_storage.py`, `application/move_jobs.py` | Deletion, verified moves and durable move jobs (`ModelStorageService` holds a `MoveJobStore`, the one place the job files are written) | HTTP and engine startup |
| `application/instance_config.py`, `application/model_listing.py`, `application/paths.py`, `application/settings_changes.py` | An entry's settings (`InstanceConfiguration`, held by `InstanceService` as its `configuration`); the model listing; browsing and creating folders; changing the machine-wide settings | HTTP |
| `application/downloads.py` | Finding download candidates and safe destinations | Model scheduling and HTTP |
| `application/engine_maintenance.py` | Engine updates, version switches and package installs, refused while a model is running | HTTP |
| `operations.py`, `operations_services.py` | The single object the routes and the gateway talk to: a façade handing each action to an `application/` service, grouped in one view per group of routes (below). The services are built in `wiring.py` and handed to it (`OperationsParts`, `OperationsServices`) | Building its own services; anything a single service could do alone |
| `gateway/core.py`, `gateway/catalogue.py`, `gateway/loading.py`, `gateway/limits.py` | One address for an agent. `Gateway` holds its collaborators: the `Catalogue` (which entry serves a name, the listing, request shapes; no state), the `CardLoader` (making room and loading; it owns the memory reading and the sweep flag, and reads memory through the `CardMemory` interface, `GatewayResources` by default) and the `Scheduler`; plus the limits it runs with | HTTP of any kind — forwarding is the web layer's job |
| `gateway/state.py`, `gateway/control.py`, `gateway/resources.py`, `gateway/stats.py`, `gateway/errors.py` | The gateway's parts: a held place and a model-plus-settings shape; the guard for the page's buttons; memory readings and waiting for the card to empty; the read-only report the Gateway page shows; the refusals the web layer turns into HTTP answers | HTTP |
| `gateway/admission/`: `scheduler.py`, `planning.py`, `parts.py`, `replaced.py` | Who gets the card next: the queue and its rules (`Scheduler`, the one owner of the lock and of the `QueueState` it guards), the decisions taken on that state (`Planner`: which run a switch is for, who is let in after a load — called only under the scheduler's lock, holding none itself), its errors and one waiting request. A waiting request is asked `still_wanted` at the head of the queue, before anything is unloaded. `replaced.py` remembers which model was taken off for which, so a call cut that way ends with `409 model_replaced` | Anything about models, engines or ports — a shape is an opaque key |
| `clients/` | Who may call (docs/access.md): the registered clients and their tokens, the door every call passes, the clients' heartbeat, web sessions and login, Settings → Security, and the On/Off switch | Who may use the card when — the schedulers decide that |
| `runtime/journal.py` | The operation log: the newest lines for the page, every line in a rotating file | What happens; it only writes it down |
| `providers/` | Subscription models answered through their vendors' CLIs: one queue per vendor, errors read from the CLI's words, usage per day | The card, its leases or its scheduler |
| `cpu_models/` | Embeddings models: their `llama-server` processes (processor, or the card while it has room), started on demand and stopped when idle, and one queue per model | The card's leases or its scheduler |
| `gateway/card_sharing.py` | `CardNeighbours`: what a card load asks of whoever borrows the card (step aside, it is over, how much you hold) | Who the neighbour is |
| `lanes.py` | `SideLanes`: the two lanes beside the card, bundled so the front door is handed one object | Decisions — it only holds and lists them |
| `runtime/lastloaded.py` | One record on disk: which models were loaded, in order, and how each was started | Deciding anything — it remembers and is read |
| `api/` | HTTP routing (`server.py`, `router.py`, one file per group of URLs in `routes/`), JSON bodies, the event stream (`sse.py`), forwarding to an engine (`passthrough.py`). `multipart.py` and `uploads.py` here only pass through the shared files of the same name | Any decision about models, engines or formats |
| `web/` | The browser interface. One file per page under `web/js/views/`, split further where a page grew large | — |

Supporting files carry no policy of their own:

| File | Purpose |
|---|---|
| `types.py` | Shared data structures. No I/O of any kind. |
| `config/store.py` | Reading and writing `config.json`, and the rules a stored value must satisfy. No decisions about what to do with it. |
| `config/migrations.py` | Bringing an older `config.json` up to the current layout. The layout has a number, `schema_version`, currently 1; a file with no number is version 0. A file newer than the application is refused. |
| `config/policy.py` | The gateway and media-job settings read into fixed, checked values with their defaults and limits in one place. |
| `config/validation.py` | Checking the whole configuration before anything starts — unknown engines, repeated ports, missing checkpoint settings, image profiles pointing nowhere — and reporting every problem at once. |
| `catalog/naming.py` | Rules about model file names — what a shard is, what a companion is. Pure text. |
| `budget.py` | How much memory models may use on this machine. Pure arithmetic. |
| `gateway/eviction.py` | Which loaded models must come off so another fits. Pure choice; it reads nothing itself. |
| `multipart.py` | Reading the few named parts AI-Lab needs from a multipart body (a form upload: text fields and files in one request) and rebuilding it with a field changed. Pure bytes; no HTTP. |
| `uploads.py` | Checking an uploaded image: its real type read from its first bytes, and its size, pixel and dimension limits. Pure bytes; no HTTP. |
| `events.py` | Publishing progress to subscribers. |
| `wiring.py` | Constructing objects and connecting them. No logic. |
| `main.py` | Reading the arguments, building the application, serving. Stops the engines on the way out, where this application is the one supervising them. |

### Why `operations.py` exists

Loading a model needs four things at once: the configuration says which
instance, the catalog finds the model on disk, the registry supplies the
engine, the runtime performs the move. None of them may import the others, and
the web layer must not make decisions — so the joining happens one layer above
the services and one below the routes.

The test for whether something belongs there: it reads as a sentence a user
would say. *Load this instance. Swap it to that model. Download this one.*

The file grew too long doing all of that itself, so most of the work has moved
one step down, into `application/`. `Operations` is still the one object the
routes and the gateway are given, but a call like `load` or `move_model` now
passes straight through to the service for that family of actions. What is
left in `operations.py` is the handful of small actions that need no service
of their own, such as changing where a storage tier lives.

The sentences are grouped in views, one per group of routes (owner, 2026-11-27:
`Operations` split). Each view binds only the services it uses, each route
module is typed with its own view, so mypy refuses a route that reaches past
it, and `Operations` is the union of the views, built one way only
(`Operations.assemble`, called by `wiring` and by the tests):

| View | Its sentences | Taken by |
|---|---|---|
| `CardView` | `configured`, `instances`, `instance`, `model_for`, `engine`, `accelerator`, `machine_budget`, `load`, `effective_params`, `unload`, `restore_last`, `instance_service` | the gateway (as `gateway.card_operations.CardOperations`), the music windows' files, `main` |
| `EntriesView` (`CardView` and more) | `logs`, `suggest_port`, `new_instance_form`, `create_instance`, `update_instance`, `apply_and_reload`, `delete_instance` | `api/routes/runtime.py` |
| `LibraryView` | `models`, `supported_formats`, `delete_model`, `move_model`, `move_jobs`, `recover_moves`, `cancel_move` | `api/routes/catalog.py`, `main` |
| `DownloadsView` | `search`, `remote_sets`, `transfers`, `download`, `cancel_download` | `api/routes/downloads.py`, `api/routes/huggingface.py` |
| `EngineUpdatesView` | the source builds and package installs (`build_status` … `update_engine`) | `api/routes/settings.py`, its installs and builds |
| `MachineSettingsView` | `settings_view`, the front door's, memory's and paths' changes, `browse`, `create_directory`, `setting_fields` | `api/routes/settings.py`, its paths, fields and folders; `api/routes/gateway.py` |
| `StorageView` | `storage_view`, `clear_storage` | `api/routes/storage.py` |

### Why `gateway/core.py` exists

An agent workflow uses several models — one to read, one to write, one to
check. Each is a separate entry on its own port, and only one of them can be on
the card. Without something in front of them, an agent naming a model that is
not running gets a refused connection and the workflow stops there.

The gateway is that front. A request names a model; if it is loaded the request
goes through, and if it is not, the card is emptied and that model is loaded
first. The agent waits longer for that one request and sees nothing else.

It sits above `operations.py` because it is a policy about *which* whole action
to perform, not a whole action itself. It sits below `api/` because it contains
no HTTP: it decides which entry serves a name and makes sure that entry is the
one on the card. Forwarding the request and streaming the answer back are the
web layer's job.

**As many models as fit. Many requests to each.** How many is not a decision
here, it is the machine: whatever the memory budget allows — what is free, less
what is held back for the machine itself. Requests to a loaded model run
together, up to the number the engine was started to serve, because that is
what the engines are built for: vLLM interleaves them in one pass, measured at
up to seventeen times the throughput as concurrency rises against about 1.4 for
llama.cpp. Making them take turns threw that away.

**How much a model needs is worked out from its settings, and never
remembered.** vLLM claims a share of the whole card and the setting says which,
so that is the answer exactly. llama.cpp gets the weights as a floor and
nothing more — measured at a 32k context, the gap between file size and card
usage ran from -476 MiB to +6,663 across four models, so a computed cache
figure would look exact and be wrong. Where the arithmetic is unavailable
everything comes off: "cannot say" must never read as "yes, they all fit".

What a model took last time is knowledge about the past, and it belongs to
whatever is making the requests. This manager reports what it measures now.

The number is the engine's own, per entry — slots for llama.cpp, sequences for
vLLM — and `Engine.concurrency` is where it is asked for. Guessing from a
setting name would mean this layer keeping a list of names it has to be told
about.

It used to be one request at a time, and the reasoning written here was that an
agent workflow is a sequence. That stopped being true the moment subagents
fanned out over one model, which is the commonest shape there is. The premise
changed; the conclusion had to.

**Which model comes off, when one has to, is decided in `gateway/eviction.py` and
never in `gateway/admission/scheduler.py`.** The gateway hands the scheduler a function that asks
`EvictionPlanner`, because a shape there is an opaque key and the scheduler
knows nothing about megabytes. The planner reads nothing itself: it works from
the gateway's last memory reading, since it runs while the scheduler's lock is
held and asking the card at that moment would stop every request.
Idle models go first, since taking one off costs no waiting, then whichever has
gone longest without a request — and everything waits for that one to finish.
A model that needs 90% of the card or more empties it completely: the other
models' figures are estimates, and adding them to an old reading can claim room
the card does not have. A model bigger than the whole card is refused.
Nothing is protected from being unloaded, and nothing is unloaded until
something needs the room.

**Requests for a different model queue, and the rules are in `gateway/admission/scheduler.py`.**
Two of them are easy to get wrong and impossible to notice afterwards:

- The moment anybody waits for another model, the door closes for the model on
  the card. Without it a busy model never goes idle, the switch never happens,
  and the other request waits for ever. Under continuous load that is not
  unlikely, it is certain.
- What arrives while a model is loading waits for the next round, even if it
  wants the model being loaded. Without it the model just loaded starves the
  one that was waiting — the same fault with the names swapped.

**The queue is served in order, and requests next to each other wanting the
same model go in together.** That is the whole rule. The run stops at the first
request wanting something else, however many more of the first model are behind
it.

Sweeping those later ones up is tempting — same model, already loaded, free —
and it was written that way first. They arrived after the request that wants
something else, though, and serving them ahead of it is what oldest-first
exists to prevent. A workflow can be held up by that older request, and no
number of cheaply-served younger ones makes up for holding it longer.

The cost is not hidden: requests that alternate between two models swap on
every one of them. Two models genuinely needed at once is the card's limit, and
no ordering rule escapes it. Nothing is traded for fewer loads — no dwell time,
no batching by size — because the fifty requests for one model may be waiting
on the answer to the one request for another.

Which gives the one thing to design workflows around: **a request must not
wait, inside itself, on another request to this gateway.** Fill every place
with things that cannot finish and nothing finishes. Fairness does not save you
from that; nothing does.

**A model plus the settings it was started with is one shape.** Two requests
for the same entry wanting different context sizes are not requests for the
same thing — one of them needs a reload — so the settings are part of what is
being asked for rather than a note attached to it.

**A client that gave up is dropped when its turn comes**, before anything is
unloaded. Reproduced on the machine before this existed: a client asked for
another model and hung up at once, and the manager took a working model off the
card to load twenty-one gigabytes for nobody. Checking after the load reproduces
it exactly, so the check is part of taking the photograph.

**The lock is never held while a model loads.** That takes up to a minute, and
everything would stop for it — including the page asking what is going on,
which is exactly when somebody wants to know.

**A switch empties the card and waits before it loads.** The driver returns
video memory a moment after a process exits, and starting a model on top of
memory that has not come back yet fails in a way that reads like the new model
being too large — which sends whoever reads it looking in the wrong place. So a
switch unloads, polls until the card is under 512 MB, and only then loads. If
it never goes quiet, the switch fails and says what is still holding it. On
unified memory there is nothing to wait for and the step is skipped.

**A request arrives in one of two shapes, and the engine says which it reads.**
Nearly every client speaks the OpenAI shape. A client written against
Anthropic's own library posts to `/v1/messages` instead — the same models
answering, only the wording of the request differs. vLLM serves both; llama.cpp
serves one.

`Engine.api_paths` is where that is stated, next to the formats the engine
reads and the settings it takes, so nothing above has to know one engine from
another. The front door registers every shape any engine can answer, and an
entry asked for a shape its engine cannot answer is refused before the card is
touched — with the entries that *would* have worked, because a client does not
know which of its models runs on which engine and a refusal that only says no
leaves it nowhere to go.

Refusing early matters: the alternative is a forty-second load followed by a
404 from the engine about a path the client never chose.

**An entry has one name, and it is typed rather than derived.** There used to
be two: an id that requests carried, and a label a person read. The label was
what the page showed and the id was what worked, so the name to send appeared
nowhere in the interface and had to be guessed or read out of the
configuration file. Worse, the gateway answered to four names for one entry —
id, label, model path, and the file at the end of it — and the first match won.

Now the id is the whole of it. It is given when the entry is made, checked for
being unique and for holding only lower-case letters, digits and hyphens, and
cannot be changed afterwards: a request carries it, so renaming would break
whatever is already sending it. Renaming is deleting and adding, which the page
already offers.

The rules are shown where the name is typed rather than in the message that
refuses it, and a configuration written before this loads unchanged with the
label dropped.

**A request can ask for the model started a particular way.** Some settings go
in a request; others decide how the process starts and cannot. Context size is
the one that matters — a model is told at startup how much it will hold, and an
agent needs room for its own instructions. Sent in the body it would reach the
engine, which does not know it and ignores it silently, so it travels in a
field of its own that the web layer reads and removes before forwarding. What
reaches the engine is exactly what would have reached it before.

**They are not saved.** `Operations.load` takes them and lays them over the
entry's own without writing anything: one request must not rewrite what
somebody chose in the page. The running model then differs from its
configuration, so `Runtime` remembers what it actually launched with and
reports the difference — otherwise the page shows a number the running model is
not using and nothing says so.

The comparison is against what is *running*, not what is configured. An earlier
request may have already reloaded it with exactly these settings, and reloading
again would cost the wait for the same answer.

Nothing here interrupts an answer. The card is taken first and only handed over
after the request in front has had its last byte, so a request wanting
different settings queues like any other. That is the difference between this
and the buttons below, which do not queue and therefore need `guard`.

**The buttons on the page are the other way in.** Requests here are safe from
each other because they queue. Load, Unload and Apply reach the engines
directly and know nothing about it, so they call `Gateway.guard` first. It
refuses while anything is running or waiting and says what it found — one
answer being written is a different thing from forty requests waiting for a
model, and the difference decides whether to go ahead.

Going ahead means a clean slate: everything in flight dies, everyone waiting is
turned away, the card is empty. Half-forced is worse than either, because the
queue behind a stopped engine describes a world that will not exist a second
later. The routes also tell the gateway when a button moves a model at all,
since the scheduler would otherwise admit a request onto a card holding
something else.

The refusal travels as `409` with a `busy` object, because a page cannot act on
a message it would have to match on the words of.

### Why `providers/` exists

Some work needs a frontier model, and the owner's subscriptions reach those
only through their command line programs: Claude Code (`claude -p`) and Codex
(`codex exec`). Open-source models run in the cloud come through opencode
(`opencode run`), whose own configuration lists them
(`docs/decisions/0002-opencode-provider.md`). All three run in the container
on its CPU, never on the graphics card. The gateway serves them under names of their own
(`claude/sonnet`, `codex/gpt-5.6-terra`, …) on the same
`POST /v1/chat/completions`, so a caller changes nothing but the name.
Decision and measured limits: `docs/decisions/0001-subscription-providers.md`.

They are a lane beside the scheduler, not inside it. The scheduler exists to
share one card; a CLI call uses none, so it must neither wait behind a model
being loaded nor hold one up. The front door asks `ProviderPool.serves(name)`
before it asks `Gateway` for a lease, and a subscription name never takes one.

```
request ──▶ routes/gateway.py ──┬─▶ ProviderPool ──▶ VendorGate ──▶ Dialect (claude | codex | opencode) ──▶ CLI process
                                └─▶ Gateway (lease) ──▶ engine on the card
```

- `settings.py` — the `providers` section: vendors (dialect, binary, home,
  limits) and model names. Checked at start-up with the other policies.
- `gate.py` — one `VendorGate` per vendor, because the allowance is the
  vendor's: places in flight, spacing between launches, and one shared pause
  after a rate limit.
- `errors.py` — a CLI says what went wrong only in prose, so the text decides:
  rate limit (pause, retry the same model), fatal (answer `502` at once, so
  the caller's fallback takes over), transient (retry after each configured
  wait). A spent allowance answers `429`.
- `dialects.py` — Strategy: how each CLI is called and where its answer is.
  The prompt goes in on standard input, in an empty scratch directory.
- `prompt.py` — chat messages to one prompt, the answer back to the OpenAI
  shape. No streaming, text only.
- `usage.py` — requests and failures per vendor per day, shown under
  `providers` in `GET /api/gateway`.

### Why `cpu_models/` exists

Some models are small enough to run on the processor, from RAM, and are
needed beside whatever is on the card: embeddings, which turn a text into a
vector to compare with others. Putting them on the card would cost a place and
a load for a model that needs neither. They run as `llama-server --embedding`
with the card hidden from it (`CUDA_VISIBLE_DEVICES` empty, no layer offloaded)
and are served on `POST /v1/embeddings`. Decision and measurements:
`docs/decisions/0003-processor-models.md`.

Like the providers, they are a lane beside the scheduler, with a queue of
their own per model. The front door asks the lanes first, through
`SideLanes`, and only a name neither serves goes to `Gateway` for a lease:

```
request ──▶ routes/gateway.py ──┬─▶ ProviderPool ──▶ CLI process (cloud)
                                ├─▶ CpuLane ──▶ queue per model ──▶ llama-server (card if room, else processor)
                                └─▶ Gateway (lease) ──▶ engine on the card
```

- `settings.py` — the `cpu_models` section: the `llama-server` binary, and per
  model its file, pooling, port, places, threads, context and idle limit.
  Checked at start-up; a port already used by an instance is refused.
- `server.py` — `CpuServer`: one model's process on one device. Started by the first request
  and waited for until `/health` answers; stopped after `idle_stop_s` unused,
  by hand, or with the manager. The manager runs it as its own child: it holds
  no card memory and starts in seconds, so systemd adds nothing.
- `placement.py` — `Placement`: card or processor for each request. The card
  when it has room, the processor otherwise; steps off the card before any
  card model loads and comes back after (`docs/decisions/0004-embeddings-borrow-the-card.md`).
  `GatewayResources._wait_until_quiet` and `InstanceService.load` (wrapped by
  `card_sharing.guard_loads` at start-up) call it
  through `card_sharing.CardNeighbours`, so the gateway, the Load button and
  the restore all follow the same rule; `main.py` connects them.
- `lane.py` — `CpuLane`: the queue per model (a bounded semaphore of
  `parallel` places), the call to the model's server, the counts shown under
  `cpu_models` in `GET /api/gateway`, `POST /api/cpu-models/{name}/start|stop`,
  and the background check that stops idle models.

Both lanes have a page of their own in the interface, **Cloud & CPU**
(`web/js/views/lanes.js`), apart from the Gateway page, whose figures are all
about the card.

### Why `catalog/naming.py` exists

The catalog applies shard rules to files on disk; the downloader applies the
same rules to a listing from Hugging Face. They must agree, or a model
downloads as one thing and appears in the library as another. Since neither may
import the other, the rules live below both.

### Why `budget.py` exists

How many models fit is a question two screens ask and one decision depends on,
and they must not answer it separately: two figures that mean the same and are
worked out twice eventually disagree, and the one on screen is the one nobody
checks.

Two pools, and they are not the same. **A dedicated card is used whole** —
nothing else on this machine wants it. **The machine's own memory is shared**
with the browser, the editor and the operating system, so a part is held back,
and that reserve is the one setting. Held back as a reserve rather than as an
allowance because a reserve stays right when the machine changes: a container
grown from 48 GB to 64 GB should offer models the extra 16.

**On Apple silicon there is one pool.** The chip and everything else draw on
the same memory, so a card figure and a machine figure would count it twice.

Two different questions, kept apart. `for_models_mb` is the pool less the
reserve and moves only when the reserve is saved — that is what a settings
screen shows. `available_mb` is what is free less the reserve and moves as
models come and go — that is what the gateway watches and what an admission
decision asks. Confusing them would either refuse a model that fits or accept
one that does not.

Counted conservatively: refusing a model that would have fitted costs a
sentence on screen, while starting one that does not costs the model that was
already working.

### Why `catalog/capabilities.py` exists

Two things a model can do are worth seeing before choosing it: whether it can
call tools, and whether it can read pictures. Neither is written down anywhere
in this project's configuration — both are properties of the weights, and the
only honest place to learn them is the model's own files.

For a directory of weights it is the config beside them, and pictures need two
marks rather than one: a vision section *and* a token to put a picture in. A
text model's config can name a vision tower it does not use, and one mark alone
was enough to claim a model could see when it could not.

For GGUF it is the chat template, which sits inside the single weights file
about 6 to 16 MB in, behind the vocabulary. A template that mentions tools is a
model that was taught to ask for them. Pictures there are a separate file
beside it, `mmproj-*.gguf`, which is what llama.cpp is handed to see with — and
so a copy of the same model downloaded without that file genuinely cannot see,
which is what the library then shows.

Reading it costs about a quarter of a second per GGUF model: 2.1 seconds for
the twenty models on the container, measured, and that is on the way to drawing
a page. So the answer is written down, in the state directory beside everything
else the manager remembers, keyed by the path with the file's size and
modification time. The second read of that library takes 26 ms. A model
replaced under the same name is read again rather than believed. A finished
download reads the new model straight away, on the download worker, so nobody
waits for it in front of a page.

**The weights decide what a model can do; a setting can only take something
away.** vLLM's "Text only" loads a model that can see without the part that
sees. So the interface subtracts: capabilities come from the files, the entry's
settings remove what they switch off, and what is left is what the running
model will actually do. Nothing may add a capability the weights do not have.

### Why `changes/` exists

An update should be a decision, not a hope. Before either engine is updated,
this answers *what would change?* — and the two engines are genuinely
different, so they are not forced to look alike.

llama.cpp is a checkout, so its changes are commits: already on disk after a
fetch, no network beyond that, and a great many of them. 138 were waiting on
the container in one measurement, of which 26 were for Vulkan, SYCL, Metal,
OpenCL and ROCm — none of which exist there — 23 were build scripts and 10 were
its own web page. So they are sorted against what this machine actually uses:
62 mattered, 76 did not. Nothing is dropped; what does not apply is kept behind
a count, because a summary that quietly throws things away is one nobody can
trust. Nothing about *this* machine is written down by hand — the accelerator
decides which hardware matters, and the configured entries decide the rest,
including whether the vision code is worth reading at all.

vLLM arrives as ready-built packages, so there are no commits and nothing is
recompiled. What there is instead is better — notes written by people, for
somebody about to install — and those are shown as written. Sifting a release
note by guessing at prefixes would damage the one thing that was written for a
reader.

But notes describe a *version*, and say nothing about what happens to this
particular machine. So `uv` is asked what it would do, without doing it.
Measured on the container: moving from the installed nightly to 0.27.1 replaces
fifteen packages and takes **eight of them backwards**, because the nightly had
pulled newer kernel libraries than the stable release pins. No release note
anywhere says that, and it is the thing most likely to break the card.

**llama.cpp has two release lines, and which one to follow is configuration.**
It tags almost every commit to master as `b10448` — 7,160 of them in the
checkout, about seven a day. On 17 August 2026 it also began `v0.1.0` and up,
in upstream's own words "stable, slower release cadence, recommended for
downstream distribution and casual users", with notes worth reading. The
default is stable. The two cannot be compared by their numbers — `b10448` and
`v0.2.0` are not on one scale — so "is there anything newer?" is asked of git:
is that tag already in this history? Exact, the same question on both lines,
and still right when somebody switches between them.

### Why `builds/installs.py` and `builds/package_install.py` exist

`builds/installs.py` only keeps the list of package-installed engines and checks, on a
timer, whether a newer version is out. The work described below is in
`builds/package_install.py`. `builds/gitapps.py` does the same job for an application
installed from git with its own Python environment, such as ComfyUI.

vLLM is not compiled here — it is 382 packages and 7.7 GB in a virtual
environment, a folder holding its own Python and everything that version needs.
Two of them sit side by side without touching each other, and that is the whole
design: **a new version goes in a new folder, and what works is never written
over.**

That is not caution for its own sake. The vLLM installed on the container when
this was written could not have been reinstalled: its wheel had left the local
cache, and the index it came from — a nightly with a git hash in its name — is
recorded nowhere on the machine. An update in place would have been
irreversible, and if the new one had not supported this card there would have
been nothing to go back to.

So: build the new one, check that it actually imports, and only then point the
engine at it. The engine is launched through a fixed path — a link called
`current` — so switching versions is repointing that link, done by writing a
new link beside it and renaming it over the top. A link deleted and recreated
has a moment where it points at nothing, and anything starting in that moment
fails for a reason nobody would guess.

Two folders is the steady state, about 16 GB. It does not grow on its own and
**nothing is ever tidied automatically**: the previous version is the way back,
and deciding it has stopped being needed is a judgement about whether the new
one has proved itself. A timer cannot make that judgement.

One thing that cannot be moved: the environment that predates this scheme. A
virtual environment's launcher scripts carry the absolute path they were built
at in their first line, so `/opt/ai/vllm/.venv/bin/vllm` starts
`/opt/ai/vllm/.venv/bin/python` **by name** — rename the folder and it starts
nothing. It is therefore left exactly where it is and understood by its
contents rather than by its name. Everything installed since is created at its
final path and has no such problem. A copy taken as a precaution before this
existed had a first line pointing back at the original and would not have
worked without it; that is measured, not supposed.

### How the interface answers for itself

Three rules, and they replaced a line at the foot of every page that said what
had just happened.

- **A success says nothing.** The page already shows it: the value is sitting
  in its field, the bar has filled, the row has changed state. A sentence
  repeating that is noise.
- **Work in progress shows on the control that was pressed** — disabled, and
  saying so. That is where the eye already is, it cannot be missed, and it
  disappears by itself. See `web/js/working.js`.
- **A failure takes the page**, with a modal. The explanation is the useful
  part — an engine that refuses a context says which one would have fitted —
  and it is worth interrupting for. See `web/js/confirm.js`.

The line that went away was below the fold, had no border and no background,
was wiped by the next action, and said things the page had already shown. Two
of the things it carried were worth keeping, and both moved somewhere better
than a footer: how long a load took now sits on the row it belongs to, where it
is still there a minute later, and what a search came back with is said where
the results would be.

A test holds this: no status module, nothing importing one, no `<footer>` in
the page. It is the easy thing to reach for and it comes back one message at a
time.

## Two decisions worth knowing

**Processes are supervised differently per platform.** On Linux, systemd owns
the engine processes, so inference survives a manager restart and returns after
a reboot; the unprivileged manager reaches systemd through one narrow sudo
helper. On macOS this application starts the processes itself, so inference
stops when the manager stops. Both sit behind `hosts.Host`, and the difference
is visible to the interface through `Capabilities` — never through an operating
system check in the code.

Instances are created at runtime, so the command line cannot live in a static
unit file. The manager writes it to `/var/lib/ai-lab/launch/<id>.json` and a
templated unit runs `ai-lab-run <id>`, which reads the file and execs. That
launcher understands nothing else. The unit runs as `ai-lab-manager`, the same
user as the manager, so a manager-written command line grants no privilege the
manager did not already have.

**Asking what is running is the expensive question, and most work does not
need it.** Which entry answers to a name, which engine runs it, what settings
it has — that is the configuration file, 0.05 ms to read. What every instance
is *doing* costs 73 ms, and the front door needs it only when something outside
may have moved a model: at startup, or after a button on the page. `configured`
answers the first kind of question and `instances` the second, and the
difference between them is the whole of the gateway's per-request cost —
measured on the container at 19 ms through it against 17.8 ms straight to the
engine.

Two things were paying for it without needing to. Working out an entry's
effective settings went through `_resolve`, which also finds the model on disk
and so walked every model directory: 11 ms for an answer made entirely of
configuration and the engine's own rules. And the front door asked what
everything was doing on every request, to notice a card somebody else had
changed — which it now asks once, after being told it might have been.

**Asking what is running is done in bulk when it is done at all.**
Drawing the model list needs the state of every configured instance, and the
gateway needs it on every request. On systemd each answer is a command — three
per instance, for whether it is active, whether it is enabled, and its pid — so
with eleven instances configured that reading cost 152 ms, which was the entire
cost of the call; the readiness probes beside it were free. A one-token request
that the engine answered in 17 ms was taking 500 ms to reach it.

`Host.statuses` asks about every instance at once. `systemctl show` accepts as
many units as it is given and answers with one block each, so the same
information costs one command rather than thirty-three: 152 ms became 15, and
the request overhead 500 ms became 140.

The method is on the interface with the one-at-a-time loop as its meaning, and
only the Linux host overrides it. On macOS this application owns the processes
and keeps them in a dictionary, so asking about one is a lookup and there is
nothing to batch — measured there, the gateway costs 39 ms against 40 ms
straight to the engine. A platform with nothing to gain says so and moves on.

**What is on the card survives a restart, and nothing else decides it.**
There used to be no answer to "what comes up after a reboot". The unit files
allow an engine to be enabled, and two of them had been, by hand, months
earlier — so a machine came back with two models on a card that holds one, and
nothing in the application could say otherwise. That flag is gone from the
interface, from the status a host reports, and from the units.

In its place, what is loaded is written down as it changes and put back when
the manager starts. More than one model can be loaded, so it is a list, in the
order they were loaded. On the way back they go on in that order and stop at
the first that does not fit: a machine given less memory since, or a larger
reserve, must not be filled past what it can hold now. Three cases, and the second and third are the ones
worth stating:

- **A machine rebooted.** Nothing is running, something was remembered, so it
  is loaded again — with the settings it was actually started with, since a
  request can ask for a bigger context than the entry is configured for and
  bringing back the same model set up differently would be a poor restore.
- **A manager restarted.** On Linux systemd owns the engines and they survive,
  which is the reason for using it. The manager comes back, finds its model
  still answering, and leaves it alone. Reloading would take the card away
  from whoever is using it.
- **The card was emptied on purpose.** That is remembered as firmly as a model
  is. Somebody who unloads and then reboots does not want it back.

The restore runs in the background: a large model takes the better part of a
minute, and the page should open at once showing it loading rather than refuse
to open until it has. A restore that cannot work is reported and dropped — this
runs while the manager is starting, and a model whose files have gone must not
stop the manager from serving.

Unloading names what it is forgetting. The gateway unloads a stray from beside
the model that stays, and that must not read as the card having been emptied.

**Engines outlive the manager on Linux and not on macOS, on purpose.** systemd
owns them there, so restarting or deploying the manager does not interrupt
inference — the point of using it. On macOS this application is the
supervisor, so it stops its engines when it exits, including on SIGTERM, which
Python's exit handlers do not cover. An engine left holding a port would
otherwise answer the next manager's health probe and turn a load that never
happened into a reported success. `Host.stop_all` is the seam: real on macOS,
deliberately empty on Linux.

A load also refuses to start when something is already answering the port that
this manager did not start, for the same reason.

**Updating an engine never guesses its compile flags.** Both machines compile
llama.cpp from git, with flags chosen for them — CUDA compiled for this exact
card, Metal with embedded shaders. Guessing those flags wrong is silent: a
working binary that quietly lost an optimisation.

So there are two ways, and the configuration decides which (`builds/source_build.py`).
When a folder for builds is configured (`source.builds`), every update is compiled into a new
folder of its own, with the CMake flags written in the configuration
(`source.cmake_args`), checked, and only then selected through a `current`
link. The previous build stays for going back. Without that folder, the old
behaviour stays: the existing `build/` directory already holds the flags, and
`cmake --build` reuses them in place.

An update is refused while any instance is running, because a linker cannot
write over an executing binary — the build would fail partway with a message
about a busy file instead of a sentence saying to unload the models. And an
update is not offered when the installed version cannot be read: a shallow
clone has no tags, its version compares as zero, and every remote tag would
look newer.

**Engines describe themselves.** An engine declares its settings through
`ParamSpec`, and that one declaration both validates incoming values and draws
the form. The path to its binary comes from configuration rather than PATH: a
machine can easily hold two builds of llama.cpp — one packaged, one compiled
with the flags you wanted — and PATH order is nobody's decision. This is why the configuration nests engine settings under `params`
rather than listing every engine's fields side by side, and why adding a text
engine touches neither the schema nor the front end.

The speech and music engines added later break that last part. Each one
names its checkpoints in its own block of settings, which
`config/validation.py` checks field by field, and the Models page lists them by
name to decide which get a button that opens their own page
(`web/js/views/runtime_card.js`).

**How long to wait for an engine: two limits, both of safety.** In normal work
nothing comes near them.

*To the first byte* covers connecting and reading the prompt — and, for a
request that did not ask for streaming, the whole answer, because such an
engine sends nothing until it has finished. *Between bytes* catches an engine
that starts answering and stops.

One number cannot do both jobs. At the slowest generation measured on either
machine, 17 tokens a second, the gap between tokens is 59 milliseconds, while a
large prompt on that same machine can take minutes before the first byte. Four
orders of magnitude apart. There used to be one limit, of an hour, which was
absurd for one job and useless for the other.

Both limits can also be set per task — text, OCR, image and so on — in
`gateway.task_timeouts`, so a slow image job does not make a text client wait
on the same clock (`config/policy.py`, `Gateway.timeouts_for`).

They and the queue length are configured rather than sent with a request: they
belong to the machine, and the right numbers on a card that reads 8,400 tokens
of prompt in under a second are not the right numbers on a Mac running a 70 GB
model at 17 tokens a second. They are edited on the Gateway page, beside the
figures somebody would read before deciding to change them.

## Measuring a load

Each step is timed:

```
unload:  stopping → process_gone → memory_released
load:    starting → process_up → weights_loading → ready
```

`process_up` means the binary is running. `ready` means it answered its own
health probe, which is the only trustworthy sign that the weights are
resident. The interval between the two is the interesting one.

During a transition the accelerator is sampled about five times a second and
every reading is published as an event. The browser draws those readings
directly, so the bar follows memory actually rising or falling rather than a
timed animation. Measured on an M3 Max, loading a 400 MB model:

```
starting          11 ms      0.0 MB
process_up        36 ms      8.0 MB
weights_loading  259 ms     92.1 MB
weights_loading  476 ms    598.4 MB
ready            700 ms    604.4 MB
```

An unload waits for memory to stop falling, not merely for the process to
exit: the two are different moments, because the driver frees asynchronously.

**The bar is the operation's progress, not the card's occupancy.** Each event
carries a `progress` between 0 and 1, worked out by the runtime, and the
browser simply draws it. Occupancy makes a poor bar: a 4 GB model on a 32 GB
card would sit at 13% while being completely loaded, and an unload would end
wherever the *other* resident model happened to leave it.

The long phase has a known destination — the weights have to arrive in full —
so it is reported as a real fraction of the model size rather than a guess. The
short phases either side get small fixed slices, because a bar that sits at
zero and then jumps is worse than one that moves while a process starts. A swap
is one continuous bar: the unload takes the first 40%, the load the rest.

Memory is still reported, as numbers rather than as the bar, and per instance
rather than per card. On Linux that figure comes from `nvidia-smi
--query-compute-apps`, whose pids inside the container match the ones systemd
reports; on macOS it is the process's resident memory.

**A model that does not fit is refused, unless the split was asked for.**
Before anything starts, the weights are compared against the free memory on the
card. That is a necessary condition and not a sufficient one — the context
cache sits on top of the weights — but when the weights alone exceed what is
free there is no point starting a process to find out, and the alternative is a
confusing crash a few seconds later.

`gpu_layers` says how much of the model goes on the card. It was removed once,
on the grounds that splitting a model between card and system memory sends
every token across the link — OCuLink here — and is slow enough that nobody
would want it. It came back as a setting rather than a rule, because how slow
is a measurement and whether it is worth it is not the code's decision. The
setting says what it costs, in the words a person reads before choosing it:
moving 20 of 80 layers off the card cut prompt reading to a ninth on this
machine, while generation suffered far less. A plan that deliberately leaves part of the model
in system memory is exempt from the fit check: there the weights are not all
meant to be on the card, so comparing the whole file against free memory
answers a question nobody asked.

On Apple silicon there is no separate video memory, so the readings carry
`memory_kind: "unified"` and report the engine process's resident memory
instead. The bar still works; it measures a different quantity, and says so.

## Testing

Everything below the service layer is injected, never imported, so tests
supply a fake host and a fake engine and need no GPU. Filesystem tests build a
directory of empty files, because a model is defined by its names and sizes.

One rule earns its keep repeatedly: an engine's readiness probe reaches the
network, so tests pass an engine whose probe answers immediately. Every other
rule — formats, validation, command line — stays the real one.

```
python3 -m unittest discover -t . -s tests
```
