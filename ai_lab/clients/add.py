"""Register a client on this machine, writing its token to a private file, never to the screen.

    python -m ai_lab.clients.add --state-dir /var/lib/ai-lab --name ai-lab-experiments \
        --lab --token-file /root/ai-lab-experiments.token

For whoever administers the machine itself (root on CT 102, the owner's
account on the Mac): the page cannot be reached from a script once login is
on, and a token shown on a terminal is a token copied into a log. The running
manager sees the new client at once (`ClientRegistry` reads its file again
when it changes). The file keeps the owner it had, so a run as root does not
lock the manager out of its own clients.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .access import CLIENTS_FILE
from .mailbox import check_client_name
from .registry import FILE_MODE, ClientRegistry


def add(state_dir: Path, name: str, token_file: Path, lab: bool = False,
        replace: bool = False) -> str:
    """Register `name`; its token goes to `token_file` (owner-only). Returns what was done, in words."""
    check_client_name(name)
    registry = ClientRegistry(state_dir / CLIENTS_FILE)
    known = {row["name"] for row in registry.names()}
    if name in known and not replace:
        raise SystemExit(f"{name} is already registered: --replace gives it a new token")
    if token_file.exists():
        raise SystemExit(f"{token_file} exists: choose a new file, so no token is overwritten")
    owner = _owner(registry.path)
    token = registry.register(name, lab=lab)
    descriptor = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(token + "\n")
    if owner is not None and os.geteuid() == 0:
        os.chown(registry.path, *owner)
    kind = "a lab client" if lab else "a client"
    return f"{name} registered as {kind}; its token is in {token_file}"


def _owner(path: Path) -> tuple[int, int] | None:
    """Who owns the clients file now, if it exists."""
    try:
        status = path.stat()
    except OSError:
        return None
    return status.st_uid, status.st_gid


def main(argv: list[str] | None = None) -> None:
    """The command line; prints what was done, never the token."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--lab", action="store_true",
                        help="also the routes approved for experiments (route_classes.LAB_ROUTES)")
    parser.add_argument("--replace", action="store_true",
                        help="give an existing client a new token")
    args = parser.parse_args(argv)
    print(add(args.state_dir, args.name, args.token_file, lab=args.lab, replace=args.replace))


if __name__ == "__main__":
    main()
