"""The registered clients and their tokens.

A token is shown once, when its client is registered, and never again: the
file keeps only its SHA-256 digest. A digest without a salt is enough here,
because a token is 32 random bytes, not a word a person chose.

A client registered as `lab` also reaches what the owner approved for
experiments (`route_classes.LAB_ROUTES`). The file is read again whenever it
changes on disk, so a client added on the machine itself (`clients.add`)
works at once, and the manager's next write keeps it.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

TOKEN_BYTES = 32
FILE_MODE = 0o600
NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def digest(token: str) -> str:
    """The stored form of a token."""
    return hashlib.sha256(token.encode()).hexdigest()


def read_private(path: Path, default: dict) -> dict:
    """A private state file's object; `default` when there is none.

    One that cannot be read stops the start with its name and what to do
    (audit L51), never with a bare JSON traceback; it is not replaced by the
    default, which for security.json would quietly drop the token requirement.
    """
    if not path.is_file():
        return dict(default)
    try:
        data = json.loads(path.read_text() or "{}")
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} cannot be read ({error}): fix it, or move it aside "
                         "to start without what it held") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object: fix it, or move it aside")
    return data


def write_private(path: Path, payload: dict) -> None:
    """Write JSON readable by the owner only, in one atomic step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(payload, stream, indent=1, sort_keys=True)
    os.replace(temporary, path)


class ClientRegistry:
    """Clients by name, each with the digest of its token, kept in one private file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stamp = self._file_stamp()
        self._clients: dict[str, dict] = self._read()

    def _read(self) -> dict[str, dict]:
        return dict(read_private(self.path, {}).get("clients", {}))

    def _file_stamp(self) -> tuple[int, int] | None:
        try:
            status = self.path.stat()
        except OSError:
            return None
        return status.st_mtime_ns, status.st_size

    def _fresh(self) -> None:
        """Read the file again if it changed on disk; under the lock."""
        stamp = self._file_stamp()
        if stamp != self._stamp:
            self._clients, self._stamp = self._read(), stamp

    def _write(self) -> None:
        write_private(self.path, {"clients": self._clients})
        self._stamp = self._file_stamp()

    def register(self, name: str, lab: bool = False) -> str:
        """A new token for `name`, replacing any earlier one. Returned only here.

        `lab`: the client also reaches what the owner approved for experiments.
        """
        if not NAME.match(name or ""):
            raise ValueError("A client name is lower-case letters, digits, '.', '_' or '-'")
        token = secrets.token_urlsafe(TOKEN_BYTES)
        row: dict = {"digest": digest(token), "registered_at": time.time()}
        if lab:
            row["lab"] = True
        with self._lock:
            self._fresh()
            self._clients[name] = row
            self._write()
        return token

    def is_lab(self, name: str) -> bool:
        """Whether this registered client is a lab client."""
        with self._lock:
            self._fresh()
            return bool(self._clients.get(name, {}).get("lab"))

    def remove(self, name: str) -> None:
        """Forget a client; its token stops working at once."""
        with self._lock:
            self._fresh()
            if name not in self._clients:
                raise KeyError(f"Unknown client: {name}")
            del self._clients[name]
            self._write()

    def names(self) -> list[dict]:
        """Every client, with when it was registered and whether it is a lab one (never its token)."""
        with self._lock:
            self._fresh()
            return [{"name": name, "registered_at": row["registered_at"],
                     "lab": bool(row.get("lab"))}
                    for name, row in sorted(self._clients.items())]

    def identify(self, token: str) -> str | None:
        """The client this token belongs to, or None."""
        wanted = digest(token)
        with self._lock:
            self._fresh()
            for name, row in self._clients.items():
                if hmac.compare_digest(row["digest"], wanted):
                    return name
        return None
