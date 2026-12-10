"""The front door: one address for every configured model.

A client names the model it wants; if that model is not loaded it is loaded
first, and the client only notices that the first request took longer.

Requests arrive in one of two shapes. Nearly everything speaks the OpenAI one.
A client written against Anthropic's own library speaks the other, and only
some engines answer it — vLLM does, llama.cpp does not. Both are accepted here
and an entry that cannot answer a shape is refused by name, because the
alternative is forwarding the request to an engine that replies 404 about a
path the client never chose.

This file decides nothing about models. It reads the name out of the body, asks
`Gateway` for a lease, and forwards the request to whichever port that lease
points at. A name that belongs to a subscription model (Claude Code, Codex)
goes to `ProviderPool` instead, and a processor model (embeddings) to
`CpuLane`: those use no card, so they never take a lease.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from ...cpu_models import EMBEDDINGS_PATH
from ...engines.base import (
    ALIGNMENT_PATHS,
    ANTHROPIC_PATHS,
    TOKENIZE_PATHS,
    DIARIZATION_PATHS,
    MUSIC_PATHS,
    MUSIC_WINDOW_PATHS,
    OCR_PATHS,
    OPENAI_PATHS,
    SPEECH_PATHS,
    TRANSCRIPTION_PATHS,
    VAD_PATHS,
)
from ...gateway.core import Gateway, engine_gone
from ...lanes import SideLanes
from ...network import LOOPBACK
from ...clients.errors import ModelReplacedError
from ...gateway.admission.parts import StillWanted
from ...types import Task
from ...multipart import MultipartBody
from ..answer_cap import Hooks, PlaceKeeper, Waits, forward, send_capped
from ...uploads import UploadRejectedError, validate_image
from .music_windows import GenerationFiles, WindowAsk, WindowCalls, register_files, window_call

# Every shape any engine here can answer. Registered as routes whatever is
# configured: a path that exists and explains why this model cannot serve it is
# more use than one that does not exist at all.
FORWARDED = tuple(dict.fromkeys(OPENAI_PATHS + ANTHROPIC_PATHS
                                + TRANSCRIPTION_PATHS + VAD_PATHS
                                + DIARIZATION_PATHS + OCR_PATHS + MUSIC_PATHS
                                + MUSIC_WINDOW_PATHS
                                + SPEECH_PATHS + ALIGNMENT_PATHS
                                + TOKENIZE_PATHS + (EMBEDDINGS_PATH,)))
NO_LANES = SideLanes()

# Which task a request path belongs to, for per-task timeouts (see
# `Gateway.timeouts_for`) and for which uploads get image validation. Paths
# that answer more than one task (`/v1/chat/completions` also transcribes)
# are not ambiguous in practice: this map is only consulted for the paths
# that are unique to a task.
_TASK_OF_PATH = {
    **dict.fromkeys(OPENAI_PATHS + ANTHROPIC_PATHS + TOKENIZE_PATHS, Task.TEXT_GENERATION),
    "/v1/audio/transcriptions": Task.TRANSCRIPTION,
    **dict.fromkeys(VAD_PATHS, Task.VAD),
    **dict.fromkeys(DIARIZATION_PATHS, Task.DIARIZATION),
    **dict.fromkeys(OCR_PATHS, Task.OCR),
    **dict.fromkeys(MUSIC_PATHS + MUSIC_WINDOW_PATHS, Task.MUSIC_GENERATION),
    **dict.fromkeys(SPEECH_PATHS, Task.SPEECH_SYNTHESIS),
    **dict.fromkeys(ALIGNMENT_PATHS, Task.ALIGNMENT),
}

# Paths whose upload is an image and must pass the configured byte/pixel/
# dimension limits with a content-sniffed MIME type before it is forwarded.
_IMAGE_UPLOAD_PATHS = frozenset(OCR_PATHS)


def register(router, operations, gateway: Gateway, lanes: SideLanes = NO_LANES,
             access=None) -> None:
    """The model routes, the catalogue, and the front door's own settings.

    `access` (`clients.access.Access`) counts a capped client's text calls
    against its caps before they take a card place; without it nothing is counted.
    """
    router.add("GET", "/v1/models", lambda **_: model_catalogue(gateway, lanes))
    router.add("GET", "/v1/models/{model}",
               lambda model, **_: model_description(gateway, lanes, model))
    # A subscription model's name has a slash (`claude/sonnet`, `codex/gpt-5.6-terra`);
    # a client sends it as two path segments, so it gets its own route.
    router.add("GET", "/v1/models/{vendor}/{model}",
               lambda vendor, model, **_: model_description(gateway, lanes, f"{vendor}/{model}"))
    router.add("GET", "/api/gateway", lambda **_: gateway_stats(gateway, lanes))

    def settings(body=None, **_):
        """Change the front door's own limits, and use them at once."""
        saved = operations.update_gateway(body or {})
        gateway.apply_settings(saved)
        return gateway_stats(gateway, lanes)

    router.add("PATCH", "/api/gateway", settings)
    windows = WindowCalls()
    for path in FORWARDED:
        router.add("POST", path, forwarder(gateway, path, lanes, windows, access))
    register_files(router, GenerationFiles(gateway, operations, windows), windows)
    if lanes.cpu is not None:
        cpu = lanes.cpu
        router.add("POST", "/api/cpu-models/{name}/start",
                   lambda name, **_: cpu.start(name))
        router.add("POST", "/api/cpu-models/{name}/stop",
                   lambda name, **_: cpu.stop(name))


def gateway_stats(gateway: Gateway, lanes: SideLanes) -> dict:
    """The card's queue, each subscription vendor's, and each processor model's."""
    stats = gateway.stats()
    if lanes.providers is not None:
        stats["providers"] = lanes.providers.stats()
    if lanes.cpu is not None:
        stats["cpu_models"] = lanes.cpu.stats()
    return stats


def model_catalogue(gateway: Gateway, lanes: SideLanes) -> dict:
    """Every configured model, in the shape an OpenAI client expects.

    Models that are not loaded are listed too. That is the point: a client is
    supposed to be able to ask for one of them. Subscription and processor
    models follow the card's.
    """
    rows = [one_model(row) for row in gateway.catalogue()] + lanes.catalogue()
    return {"object": "list", "data": rows}


def model_description(gateway: Gateway, lanes: SideLanes, name: str) -> dict:
    """One model, on the card, by subscription or on the processor, with its details."""
    return lanes.describe(name) or one_model(gateway.describe(name), detailed=True)


# Extra details only `GET /v1/models/{model}` carries: too long for a listing.
# `live` is the running engine's own report (the context pool for vLLM).
_DETAIL_FIELDS = ("model_id", "params", "speech_form", "music_form", "live")


def one_model(row: dict, detailed: bool = False) -> dict:
    """One model in the OpenAI shape, with this project's details beside it."""
    extra = {"loaded": row["loaded"], "ready": row["ready"],
             "port": row["port"], "shapes": row["shapes"],
             "task": row["task"], "capabilities": row["capabilities"]}
    if detailed:
        extra.update({key: row[key] for key in _DETAIL_FIELDS if key in row})
    return {
        "id": row["id"],
        "object": "model",
        "owned_by": row["engine"],
        # Not part of the OpenAI shape, and harmless to a client that ignores
        # unknown fields. It says which models are up and what each can do.
        "ai_lab": extra,
    }


# Where a client puts settings the model has to be *started* with, rather than
# ones that go in a request. Anything else in the body belongs to the engine and
# is passed through untouched.
SETTINGS_FIELD = "ai_lab"


def forwarder(gateway: Gateway, path: str, lanes: SideLanes = NO_LANES,
               windows: WindowCalls | None = None, access=None):
    """The handler for one forwarded path.

    Calls are served first come, first served (the approved list, A3): who may
    use the card when is the schedulers' business, not AI-Lab's. A reservation
    header an older client still sends is ignored.

    A capped client's text call (`clients/caps.py`) is counted before it asks
    for a place, and refused at once when it would go over its caps; what it
    counted is given back when the answer closes, with the place.
    """
    def handle(body=None, alive=None, cut=None, headers=None, **_):
        """One call of this shape: counted tokens, a side lane, or the card."""
        payload = body or {}
        wanted = _model_name(payload)
        if path in TOKENIZE_PATHS:
            return _count_tokens(gateway, path, payload, wanted)
        side = _side_lane(lanes, path, payload, wanted, alive)
        if side is not None:
            return side
        if path in MUSIC_WINDOW_PATHS and windows is not None:
            if isinstance(payload, MultipartBody):
                raise ValueError("a window call takes a JSON request")
            call = _Call(wanted, alive, cut)
            return window_call(gateway, path, WindowAsk(payload, wanted, _start_settings(payload), alive),
                               windows, lambda lease: _forward(gateway, lease, path, payload, call))
        _check_upload(gateway, path, payload)
        call = _Call(wanted, alive, cut)
        lease = _take_place(gateway, path, payload, call, (access, headers))
        # Everything from here gives the place back if it fails: a leaked place
        # breaks nothing visibly, the card simply has one fewer place for ever.
        try:
            return _forward(gateway, lease, path, payload, call)
        except BaseException:
            call.release()
            raise
    return handle


def _take_place(gateway: Gateway, path: str, payload, call: _Call, caller):
    """Count a capped client's call, then take a card place; both given back by `call.release`."""
    access, headers = caller
    give_back = (access.admit_call(headers, path, payload, gateway.patience.default_max_tokens)
                 if access is not None else _nothing)
    try:
        lease = gateway.acquire(call.model, shape=path, settings=_start_settings(payload),
                                still_wanted=call.alive)
    except BaseException:
        give_back()
        raise

    def release() -> None:
        """Give back the card's place and the client's cap, once the answer ended."""
        lease.release()
        give_back()
    call.release = release
    return lease


def _nothing() -> None:
    return None


def _count_tokens(gateway: Gateway, path: str, payload, wanted: str):
    """Count a text's tokens with a loaded model's tokenizer: no card place, no queue, no load.

    The engine counts on the processor, not the card, so a count never waits
    for a place and takes none from anybody. A model that is not loaded cannot
    count, and is not loaded for it: the answer is a 409 with `ai_lab.reason`
    `model_not_loaded` (owner's decision, 22 October 2026).
    """
    if isinstance(payload, MultipartBody):
        raise ValueError("counting tokens takes a JSON request")
    port, name = gateway.where_loaded(wanted, path)
    request = {key: value for key, value in payload.items() if key != SETTINGS_FIELD}
    request["model"] = name
    first_byte_s, between_bytes_s = gateway.timeouts_for(Task.TEXT_GENERATION)
    return forward(f"http://{LOOPBACK}:{port}{path}", request,
                   Waits(first_byte_s, between_bytes_s), Hooks())


class _Call:
    """The model a call named, whether its client is still there, and why AI-Lab may cut it."""

    def __init__(self, model: str, alive: StillWanted | None,
                 cut: Callable[[], Exception | None] | None = None) -> None:
        self.model = model
        self.alive = alive
        self.cut = cut
        self.started = time.time()
        # Gives back the card place and whatever else the call holds (`_take_place`).
        self.release: Callable[[], None] = _nothing

    def reason_to_cut(self, gateway: Gateway, instance_id: str) -> Exception | None:
        """AI-Lab switched Off, or this call's model taken off for another (A7)."""
        reason = self.cut() if self.cut is not None else None
        if reason is not None:
            return reason
        by = gateway.replacements.since(instance_id, self.started)
        if by is None:
            return None
        return ModelReplacedError(f"{instance_id} was taken off the card for {by}",
                                  model=instance_id, replaced_by=by)


def _side_lane(lanes: SideLanes, path: str, payload, wanted: str,
               alive: StillWanted | None = None) -> dict | None:
    """The answer from a lane beside the card, or None when the card serves this name.

    A subscription call gets `alive`, so a client that leaves (a cancelled
    lot) ends its CLI instead of letting it spend the vendor's allowance.
    """
    if lanes.providers is not None and lanes.providers.serves(wanted):
        _json_only(payload, "subscription")
        return lanes.providers.complete(path, payload, still_wanted=alive)
    if lanes.cpu is not None and lanes.cpu.serves(wanted):
        _json_only(payload, "processor")
        return lanes.cpu.embed(path, payload)
    return None


def _json_only(payload, what: str) -> None:
    if isinstance(payload, MultipartBody):
        raise ValueError(f"{what} models take a JSON request")


def _model_name(payload) -> str:
    wanted = (payload.field("model") if isinstance(payload, MultipartBody)
              else payload.get("model"))
    if not wanted:
        raise ValueError("the request must name a model")
    return wanted


def _check_upload(gateway: Gateway, path: str, payload) -> None:
    """An uploaded image must pass the configured size limits first."""
    if path not in _IMAGE_UPLOAD_PATHS or not isinstance(payload, MultipartBody):
        return
    uploaded = payload.raw("file")
    if uploaded is None:
        raise ValueError("the request must contain an image file")
    try:
        validate_image(uploaded, max_bytes=gateway.max_upload_bytes,
                       max_pixels=gateway.max_upload_pixels,
                       max_dimension=gateway.max_upload_dimension)
    except UploadRejectedError as error:
        raise ValueError(str(error)) from None


def _start_settings(payload) -> dict | None:
    """Settings the model must be started with, carried in our own field.

    The engine does not know them and would ignore them without a word, so
    they are read here and removed before forwarding.
    """
    settings = (None if isinstance(payload, MultipartBody)
                else payload.get(SETTINGS_FIELD) or None)
    if settings is not None and not isinstance(settings, dict):
        raise ValueError(f"{SETTINGS_FIELD} must be an object of settings")
    return settings


def _outgoing(lease, payload, wanted: str) -> tuple[bytes | dict, str, bool]:
    """The body for the engine, its content type, and whether streaming was asked for."""
    # The engine knows its own model by a different name than the entry does,
    # and rejects a name it does not recognise. The lease carries it.
    name = lease.model_name or wanted
    if isinstance(payload, MultipartBody):
        return payload.replace("model", name), payload.content_type, False
    # Fields the engine refuses with its settings are left out rather than
    # turned into an error every caller would have to learn to avoid.
    request = {key: value for key, value in payload.items()
               if key != SETTINGS_FIELD and key not in lease.drop}
    request["model"] = name
    return request, "application/json", bool(payload.get("stream"))


def _forward(gateway: Gateway, lease, path: str, payload, call: _Call):
    """Send the request to the leased engine, by the name that engine knows.

    The call's own release gives the place back (and what else it holds);
    a call that did not come through `_take_place` uses the lease's.
    """
    outgoing, content_type, streaming = _outgoing(lease, payload, call.model)
    # Time to the first token only when streaming was asked for: otherwise the
    # first byte is the whole generation and the average measures neither.
    timed = ((lambda seconds: gateway.first_token(seconds, lease.instance_id))
             if streaming else None)
    keeper = PlaceKeeper(lease.release if call.release is _nothing else call.release)
    # A stalled engine is restarted, once, so the next requests do not stall too.
    hooks = Hooks(on_close=keeper, on_first_chunk=timed,
                  on_stall=lambda reason: gateway.engine_stalled(lease.instance_id, reason))
    waits = _waits(gateway, lease, path, call)

    # A text too long for the model comes back with the limit and its size as
    # numbers next to the engine's sentence (`context_limit`).
    def send(body):
        """Forward the body to the engine holding the lease.

        An engine that refuses the connection has ended behind the gateway's
        back: it is taken off the book and the client is told 503, so a retry
        loads it again (`Gateway.engine_gone`).
        """
        try:
            return forward(f"http://{LOOPBACK}:{lease.port}{path}", body, waits, hooks,
                           content_type=content_type)
        except ConnectionRefusedError as error:
            raise engine_gone(gateway, lease.instance_id, str(error) or "connection refused") from error
    if not isinstance(outgoing, dict) or not lease.text:
        return send(outgoing)
    return send_capped(send, outgoing, path, gateway.patience.default_max_tokens, keeper)


def _waits(gateway: Gateway, lease, path: str, call: _Call) -> Waits:
    """How long to wait, and what to keep looking at: the client, and the engine's progress.

    An engine that keeps work counters (vLLM) is judged by them: no limit on
    waiting, a cut only when it does no work at all (`gateway.patience`). Any
    other keeps the two plain waits of its kind of request.
    """
    first_byte_s, between_bytes_s = gateway.timeouts_for(
        _TASK_OF_PATH.get(path, Task.TEXT_GENERATION))
    patience = gateway.patience
    progress = lease.progress
    return Waits(first_byte_s, between_bytes_s, client_here=call.alive,
                 cut=lambda: call.reason_to_cut(gateway, lease.instance_id),
                 idle_for=progress.idle_for if progress is not None else None,
                 stall_s=patience.stall_s, safety_s=patience.safety_s)
