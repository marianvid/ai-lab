"""The owner's TODO list for AI-Lab, shown on the TODO page (the owner, 2026-11-29).

One list for both machines, kept in the private `opts` repository as
`todo.json` and placed beside each machine's configuration: CT 102 gets it
with each deploy (`/etc/ai-lab/todo.json`), the Mac reads it where its
configuration is. Read-only here: the ai-lab discussion keeps it up to date.

Each item says where it applies (`both`, `mac`, `linux`), whose move it is
(`owner`, `ai-lab`, or another team by name) and its state (`todo`,
`waiting`, `kept` — kept as it is, on the owner's word). The page shows the
items common to both and this machine's, then the other machine's, folded.

The file is read on every request, so a new list shows at once. One that
cannot be read is said on the page, never a broken page.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FILE_NAME = "todo.json"
WHERE = ("both", "mac", "linux")
STATES = ("todo", "waiting", "kept")
TEXT_FIELDS = ("id", "title", "detail", "who", "since")


def this_machine() -> str:
    """`mac` on macOS, `linux` elsewhere: the two machines AI-Lab runs on."""
    return "mac" if sys.platform == "darwin" else "linux"


class TodoList:
    """The list at `path`, as this machine's page shows it."""

    def __init__(self, path: Path, machine: str | None = None) -> None:
        self.path = Path(path)
        self.machine = machine or this_machine()

    def view(self) -> dict:
        """The items, each marked `here` when it applies to this machine; `problem` when unreadable."""
        answer: dict = {"machine": self.machine, "items": [], "problem": ""}
        if not self.path.is_file():
            answer["problem"] = f"No TODO list on this machine: {FILE_NAME} is not beside the configuration."
            return answer
        try:
            raw = json.loads(self.path.read_text())
            rows = raw.get("items", []) if isinstance(raw, dict) else None
            if not isinstance(rows, list):
                raise ValueError("it holds no list of items")
            answer["items"] = [self._item(row, index) for index, row in enumerate(rows)]
        except (OSError, ValueError) as error:
            answer["problem"] = f"The TODO list cannot be read: {error}"
        return answer

    def _item(self, row, index: int) -> dict:
        """One item, checked; ValueError naming the item and the field."""
        if not isinstance(row, dict):
            raise ValueError(f"item {index + 1} is not an object")
        item = {key: str(row.get(key) or "").strip() for key in TEXT_FIELDS}
        if not item["title"]:
            raise ValueError(f"item {index + 1} has no title")
        where, state = row.get("where", "both"), row.get("state", "todo")
        if where not in WHERE:
            raise ValueError(f"item {index + 1}: where must be one of {', '.join(WHERE)}")
        if state not in STATES:
            raise ValueError(f"item {index + 1}: state must be one of {', '.join(STATES)}")
        return {**item, "where": where, "state": state,
                "here": where in ("both", self.machine)}
