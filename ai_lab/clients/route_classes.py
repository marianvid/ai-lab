"""Which routes a registered client's token reaches: the model API, and for a lab client a bit more.

Everything else is management: Security, the clients and their tokens, the
settings, the entries and their loads, the engines' installs and builds, the
downloads, the library, storage, the switch, the journal, the card's health.
Those are for the page: its session when login is off, a logged-in one when it
is on (radio-lab, `2026-11-27-ai-lab-admin-routes-need-a-login`). The list of
every route, its class and who calls it is in that request's `ai-lab.md`.

A **lab client** (`ClientRegistry`, `lab: true`) also reaches what the owner
approved for experiments on the card (2026-11-29, in ai-lab): the entries
(create, change, load, unload, apply), the engines (fetch, build, install,
activate: code AI-Lab already trusts), model downloads, moves between the
disks, the Settings page, and the reads those need. Never: Security and the
password, the clients and their tokens, any delete, the On/Off switch, the
card health's two buttons, and an engine's binary (any program on the machine).
"""

from __future__ import annotations

# Every model call, model listing and song file is under /v1/.
MODEL_PREFIX = "/v1/"
# Outside /v1/: counting tokens, the caller's own heartbeat and mailbox, and the
# gateway's state a client reads (the queue, the logins, the usage limits).
MODEL_ROUTES = frozenset({("POST", "/tokenize"), ("POST", "/api/clients/heartbeat"),
                          ("GET", "/api/mailbox"), ("POST", "/api/mailbox"),
                          ("GET", "/api/gateway")})


# What a lab client reaches beyond the model API, by method and route pattern
# (`{name}` is one path segment). The owner's list: entries, engines, (a)
# downloads, (b) moves, (e) settings; deletes and switches are left out.
LAB_ROUTES = frozenset({
    # the reads the page shows for those
    ("GET", "/api/browse"), ("GET", "/api/builds"), ("GET", "/api/builds/{engine}/changes"),
    ("GET", "/api/downloads"), ("GET", "/api/file-settings"), ("GET", "/api/formats"),
    ("GET", "/api/gpu-health"), ("GET", "/api/gpu-health/alerts"),
    ("GET", "/api/gpu-health/history"), ("GET", "/api/gpu-health/report"),
    ("GET", "/api/gpu-health/summary"), ("GET", "/api/hf/search"), ("GET", "/api/hf/sets"),
    ("GET", "/api/image-profiles"), ("GET", "/api/installs"), ("GET", "/api/installs/{engine}"),
    ("GET", "/api/instances"), ("GET", "/api/instances/new"),
    ("GET", "/api/instances/{id}/logs"), ("GET", "/api/journal"), ("GET", "/api/memory"),
    ("GET", "/api/models"), ("GET", "/api/models/moves"), ("GET", "/api/power"),
    ("GET", "/api/setting-fields"), ("GET", "/api/settings"), ("GET", "/api/storage"),
    # the entries and their loads
    ("POST", "/api/instances"), ("PATCH", "/api/instances/{id}"),
    ("POST", "/api/instances/{id}/apply"), ("POST", "/api/instances/{id}/load"),
    ("POST", "/api/instances/{id}/unload"),
    ("POST", "/api/cpu-models/{name}/start"), ("POST", "/api/cpu-models/{name}/stop"),
    # the engines: fetch, build, install, activate, the binary
    ("POST", "/api/builds/{engine}/check"), ("POST", "/api/builds/{engine}/update"),
    ("POST", "/api/builds/{engine}/{name}/activate"), ("POST", "/api/installs/{engine}"),
    ("POST", "/api/installs/{engine}/components/{name}/update"),
    ("POST", "/api/installs/{engine}/{name}/activate"),
    # Not `PATCH /api/engines/{engine}/binary`: it names any program on the
    # machine for the next load to run, which is every power on the never
    # list at once (the reviewer, 2026-11-29). The owner sets it on the page.
    # (a) downloads, (b) moves
    ("POST", "/api/downloads"), ("POST", "/api/downloads/{id}/cancel"),
    ("POST", "/api/directories"),
    ("POST", "/api/models/{model_id}/move"), ("POST", "/api/models/moves/{job_id}/cancel"),
    # (e) settings
    ("PATCH", "/api/gateway"), ("PATCH", "/api/memory"), ("PATCH", "/api/setting-fields"),
    ("PATCH", "/api/models-root"), ("PATCH", "/api/model-roots/{id}"),
    ("PATCH", "/api/repositories/{id}"),
})


def _matches(pattern: str, path: str) -> bool:
    """Whether `path` is `pattern` with each `{name}` standing for one non-empty segment."""
    wanted, given = pattern.strip("/").split("/"), path.strip("/").split("/")
    return len(wanted) == len(given) and all(
        part == segment or (part.startswith("{") and part.endswith("}") and segment)
        for part, segment in zip(wanted, given, strict=True))


def lab_route(method: str, path: str) -> bool:
    """Whether a lab client's token may call this route (beyond the model API)."""
    method = method.upper()
    return any(method == wanted and _matches(pattern, path) for wanted, pattern in LAB_ROUTES)


def model_api(method: str, path: str) -> bool:
    """Whether a client's token may call this route; False means it is for the page."""
    return path.startswith(MODEL_PREFIX) or (method.upper(), path) in MODEL_ROUTES
