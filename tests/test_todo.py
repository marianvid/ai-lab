"""The owner's TODO list: one file for both machines, each showing what applies to it (ai_lab/config/todo.py)."""

import json
import unittest
from unittest import mock

from ai_lab.api.router import Router
from ai_lab.api.routes import RouteParts, register_all
from ai_lab.api.routes import todo as todo_routes
from ai_lab.config.todo import TodoList, this_machine
from tests.support import temporary

ITEMS = [
    {"id": "both-one", "title": "Common", "where": "both", "state": "todo", "who": "ai-lab"},
    {"id": "mac-one", "title": "Mac only", "where": "mac", "state": "waiting", "who": "music"},
    {"id": "linux-one", "title": "Linux only", "where": "linux", "state": "kept", "who": "owner",
     "detail": "kept on the owner's word", "since": "2026-11-29"},
]


class TodoListTests(unittest.TestCase):
    def write(self, payload) -> TodoList:
        path = temporary.folder(self) / "todo.json"
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
        return TodoList(path, "linux")

    def test_each_machine_marks_the_common_items_and_its_own_as_here(self):
        path = temporary.folder(self) / "todo.json"
        path.write_text(json.dumps({"items": ITEMS}))
        for machine, here in (("linux", {"both-one", "linux-one"}), ("mac", {"both-one", "mac-one"})):
            with self.subTest(machine):
                view = TodoList(path, machine).view()
                self.assertEqual((view["machine"], view["problem"]), (machine, ""))
                self.assertEqual({item["id"] for item in view["items"] if item["here"]}, here)
                self.assertEqual(len(view["items"]), 3, "the other machine's items are kept, folded")

    def test_an_item_keeps_its_text_and_defaults_to_both_and_to_do(self):
        view = self.write({"items": [ITEMS[2], {"title": "  Bare  ", "detail": None}]}).view()
        kept, bare = view["items"]
        self.assertEqual(bare["detail"], "", "a JSON null showed as the text None")
        self.assertEqual((kept["detail"], kept["since"], kept["who"]),
                         ("kept on the owner's word", "2026-11-29", "owner"))
        self.assertEqual((bare["title"], bare["where"], bare["state"], bare["here"]),
                         ("Bare", "both", "todo", True))

    def test_a_list_that_cannot_be_read_is_said_and_shows_nothing(self):
        cases = {
            "not JSON": "{",
            "no title": {"items": [{"where": "mac"}]},
            "a place it does not know": {"items": [{"title": "x", "where": "windows"}]},
            "a state it does not know": {"items": [{"title": "x", "state": "done"}]},
            "an item that is not an object": {"items": ["x"]},
            "items that are not a list": {"items": 3},
        }
        for case, payload in cases.items():
            with self.subTest(case):
                view = self.write(payload).view()
                self.assertEqual(view["items"], [])
                self.assertIn("cannot be read", view["problem"])

    def test_no_file_is_said_by_name(self):
        view = TodoList(temporary.folder(self) / "todo.json", "mac").view()
        self.assertEqual(view["items"], [])
        self.assertIn("todo.json is not beside the configuration", view["problem"])

    def test_the_file_is_read_again_on_every_request(self):
        todo = self.write({"items": ITEMS[:1]})
        self.assertEqual(len(todo.view()["items"]), 1)
        todo.path.write_text(json.dumps({"items": ITEMS}))
        self.assertEqual(len(todo.view()["items"]), 3)

    def test_this_machine_is_mac_on_macos_and_linux_elsewhere(self):
        with mock.patch("sys.platform", "darwin"):
            self.assertEqual(this_machine(), "mac")
        with mock.patch("sys.platform", "linux"):
            self.assertEqual(this_machine(), "linux")


class RouteTests(unittest.TestCase):
    def test_the_route_answers_the_view(self):
        router = Router()
        todo_routes.register(router, TodoList(temporary.folder(self) / "todo.json", "linux"))
        found = router.match("GET", "/api/todo")
        assert found is not None
        self.assertEqual(found[0](**found[1])["machine"], "linux")

    def test_the_page_reads_the_list_through_one_route(self):
        router = Router()
        todo = TodoList(temporary.folder(self) / "todo.json", "mac")
        register_all(router, mock.MagicMock(), RouteParts(todo=todo))
        self.assertIn(("GET", "/api/todo"), set(router.patterns()))
        found = router.match("GET", "/api/todo")
        assert found is not None
        handler, params = found
        self.assertEqual(handler(**params)["machine"], "mac")


if __name__ == "__main__":
    unittest.main()
