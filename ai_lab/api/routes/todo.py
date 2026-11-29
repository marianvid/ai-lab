"""The TODO page's one read (`config.todo.TodoList`)."""

from __future__ import annotations


def register(router, todo) -> None:
    """`GET /api/todo`: the list as this machine shows it."""
    router.add("GET", "/api/todo", lambda **_: todo.view())
