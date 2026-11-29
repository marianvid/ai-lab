"""A lab client: what its token reaches beyond the model API, and how it is made (the owner, 2026-11-29).

The owner's list: the entries (create, change, load, unload, apply), the
engines (fetch, build, install, activate), (a) model downloads, (b) moves
between the disks, (e) settings. Never Security and the password, the clients
and their tokens, any delete, the On/Off switch.
"""

from __future__ import annotations

import io
import json
import os
import stat
import unittest
from contextlib import redirect_stdout
from unittest import mock

from ai_lab.api.routes import RouteParts
from ai_lab.api.server import build_router
from ai_lab.clients import add
from ai_lab.clients.access import CLIENTS_FILE, Access
from ai_lab.clients.errors import ManagementNeedsLoginError
from ai_lab.clients.registry import ClientRegistry
from ai_lab.clients.route_classes import lab_route, model_api
from tests.support import temporary

# Every route of a full router a lab token reaches beyond the model API. A new
# management route is closed to it unless it is added here on purpose.
LAB = {
    ("GET", "/api/browse"), ("GET", "/api/builds"), ("GET", "/api/builds/{engine}/changes"),
    ("GET", "/api/downloads"), ("GET", "/api/file-settings"), ("GET", "/api/formats"),
    ("GET", "/api/gpu-health"), ("GET", "/api/gpu-health/alerts"), ("GET", "/api/gpu-health/history"),
    ("GET", "/api/gpu-health/report"), ("GET", "/api/gpu-health/summary"), ("GET", "/api/hf/search"),
    ("GET", "/api/hf/sets"), ("GET", "/api/image-profiles"), ("GET", "/api/installs"),
    ("GET", "/api/installs/{engine}"), ("GET", "/api/instances"), ("GET", "/api/instances/new"),
    ("GET", "/api/instances/{id}/logs"), ("GET", "/api/journal"), ("GET", "/api/memory"),
    ("GET", "/api/models"), ("GET", "/api/models/moves"), ("GET", "/api/power"),
    ("GET", "/api/setting-fields"), ("GET", "/api/settings"), ("GET", "/api/storage"),
    ("POST", "/api/instances"), ("PATCH", "/api/instances/{id}"), ("POST", "/api/instances/{id}/apply"),
    ("POST", "/api/instances/{id}/load"), ("POST", "/api/instances/{id}/unload"),
    ("POST", "/api/cpu-models/{name}/start"), ("POST", "/api/cpu-models/{name}/stop"),
    ("POST", "/api/builds/{engine}/check"), ("POST", "/api/builds/{engine}/update"),
    ("POST", "/api/builds/{engine}/{name}/activate"), ("POST", "/api/installs/{engine}"),
    ("POST", "/api/installs/{engine}/components/{name}/update"),
    ("POST", "/api/installs/{engine}/{name}/activate"),
    ("POST", "/api/downloads"), ("POST", "/api/downloads/{id}/cancel"), ("POST", "/api/directories"),
    ("POST", "/api/models/{model_id}/move"), ("POST", "/api/models/moves/{job_id}/cancel"),
    ("PATCH", "/api/gateway"), ("PATCH", "/api/memory"), ("PATCH", "/api/setting-fields"),
    ("PATCH", "/api/models-root"), ("PATCH", "/api/model-roots/{id}"), ("PATCH", "/api/repositories/{id}"),
}
# What a lab token must never reach, whatever is added later.
NEVER = {
    ("GET", "/api/security"), ("PATCH", "/api/security"), ("POST", "/api/security/password"),
    ("POST", "/api/logout"), ("GET", "/api/clients"), ("POST", "/api/clients"),
    ("DELETE", "/api/clients/{name}"), ("PATCH", "/api/clients/{name}/caps"),
    ("DELETE", "/api/instances/{id}"), ("DELETE", "/api/models/{model_id}"),
    ("DELETE", "/api/storage/{id}"), ("DELETE", "/api/builds/{engine}/{name}"),
    ("DELETE", "/api/installs/{engine}/{name}"), ("POST", "/api/power"),
    ("POST", "/api/gpu-health/baseline/reset"), ("POST", "/api/gpu-health/test-alarm"),
    # Any program on the machine, run by the next load (the reviewer, 2026-11-29).
    ("PATCH", "/api/engines/{engine}/binary"),
}


def concrete(path: str) -> str:
    """A pattern with every `{name}` filled in, as a real call names it."""
    return "/".join("x1" if part.startswith("{") else part for part in path.split("/"))


class LabRoutesTests(unittest.TestCase):
    def routes(self) -> set[tuple[str, str]]:
        parts = RouteParts(gateway=mock.MagicMock(), access=mock.MagicMock(), journal=mock.MagicMock(),
                           todo=mock.MagicMock(),
                           lanes=mock.MagicMock(), images=mock.MagicMock(), gpu_health=mock.MagicMock())
        return set(build_router(mock.MagicMock(), parts).patterns())

    def test_a_full_router_opens_to_a_lab_token_exactly_the_owners_list(self):
        routes = self.routes()
        opened = {route for route in routes
                  if not model_api(*route) and lab_route(route[0], concrete(route[1]))}
        self.assertEqual(opened, LAB & routes)
        self.assertEqual(LAB - routes, set(), "a listed route the router no longer has")

    def test_security_the_clients_deletes_and_the_switch_stay_closed(self):
        for method, path in NEVER:
            with self.subTest(f"{method} {path}"):
                self.assertFalse(lab_route(method, concrete(path)))

    def test_a_pattern_stands_for_one_segment_only(self):
        self.assertTrue(lab_route("post", "/api/instances/qwen38/load"))
        self.assertFalse(lab_route("POST", "/api/instances//load"))
        self.assertFalse(lab_route("POST", "/api/instances/a/b/load"))
        self.assertFalse(lab_route("GET", "/api/instances/qwen38"))


class DoorTests(unittest.TestCase):
    def setUp(self):
        self.access = Access.in_folder(temporary.folder(self), log=lambda _line: None)
        self.access.set_password("a long password", None)
        self.access.update_security({"login_required": True, "require_token": True})

    def token(self, name: str, lab: bool) -> dict:
        return {"Authorization": f"Bearer {self.access.register(name, lab=lab)['token']}"}

    def test_a_lab_token_reaches_the_approved_routes_and_nothing_else(self):
        lab = self.token("ai-lab-experiments", lab=True)
        door = self.access.door
        for method, path in (("POST", "/api/instances/qwen38/load"), ("PATCH", "/api/setting-fields"),
                             ("POST", "/api/builds/vllm/update"), ("POST", "/api/downloads"),
                             ("POST", "/api/models/m1/move"), ("POST", "/v1/chat/completions")):
            with self.subTest(f"{method} {path}"):
                self.assertEqual(door.admit(method, path, lab), "ai-lab-experiments")
        for method, path in (("PATCH", "/api/security"), ("POST", "/api/clients"),
                             ("DELETE", "/api/instances/qwen38"), ("POST", "/api/power"),
                             ("PATCH", "/api/engines/llamacpp/binary")):
            with self.subTest(f"{method} {path}"), self.assertRaises(ManagementNeedsLoginError):
                door.admit(method, path, lab)

    def test_an_ordinary_token_still_reaches_the_model_api_only(self):
        plain = self.token("scheduler-linux", lab=False)
        with self.assertRaises(ManagementNeedsLoginError):
            self.access.door.admit("POST", "/api/instances/qwen38/load", plain)
        self.assertEqual(self.access.door.admit("POST", "/v1/chat/completions", plain),
                         "scheduler-linux")

    def test_the_clients_list_says_which_are_lab_clients(self):
        self.token("ai-lab-experiments", lab=True)
        self.token("scheduler-linux", lab=False)
        listed = {row["name"]: row["lab"] for row in self.access.clients()["clients"]}
        self.assertEqual(listed, {"ai-lab-experiments": True, "scheduler-linux": False})


class RegistryTests(unittest.TestCase):
    def test_a_file_from_before_lab_clients_has_none(self):
        path = temporary.folder(self) / CLIENTS_FILE
        path.write_text(json.dumps({"clients": {"old": {"digest": "0" * 64, "registered_at": 1.0}}}))
        registry = ClientRegistry(path)
        self.assertFalse(registry.is_lab("old"))
        self.assertEqual(registry.names(), [{"name": "old", "registered_at": 1.0, "lab": False}])

    def test_a_client_added_by_another_process_is_seen_and_kept(self):
        path = temporary.folder(self) / CLIENTS_FILE
        running = ClientRegistry(path)
        first = running.register("scheduler-linux")
        token = ClientRegistry(path).register("ai-lab-experiments", lab=True)   # the machine's own command
        self.assertEqual(running.identify(token), "ai-lab-experiments")
        self.assertTrue(running.is_lab("ai-lab-experiments"))
        running.register("scheduler-mac")                    # the manager's next write keeps it
        again = ClientRegistry(path)
        self.assertEqual({row["name"] for row in again.names()},
                         {"scheduler-linux", "ai-lab-experiments", "scheduler-mac"})
        self.assertEqual(again.identify(first), "scheduler-linux")


class AddCommandTests(unittest.TestCase):
    def setUp(self):
        self.folder = temporary.folder(self)
        self.token_file = self.folder / "experiments.token"

    def run_add(self, *extra: str) -> str:
        printed = io.StringIO()
        with redirect_stdout(printed):
            add.main(["--state-dir", str(self.folder), "--name", "ai-lab-experiments",
                      "--token-file", str(self.token_file), *extra])
        return printed.getvalue()

    def test_the_token_goes_to_a_private_file_and_never_to_the_screen(self):
        printed = self.run_add("--lab")
        token = self.token_file.read_text().strip()
        self.assertNotIn(token, printed)
        self.assertIn("registered as a lab client", printed)
        self.assertEqual(stat.S_IMODE(os.stat(self.token_file).st_mode), 0o600)
        registry = ClientRegistry(self.folder / CLIENTS_FILE)
        self.assertEqual(registry.identify(token), "ai-lab-experiments")
        self.assertTrue(registry.is_lab("ai-lab-experiments"))

    def test_a_known_name_or_an_existing_file_is_refused(self):
        self.run_add()
        with self.assertRaisesRegex(SystemExit, "already registered"):
            self.run_add()
        with self.assertRaisesRegex(SystemExit, "exists"):
            self.run_add("--replace")

    def test_replace_gives_a_new_token_and_the_old_one_stops(self):
        self.run_add()
        old = self.token_file.read_text().strip()
        self.token_file = self.folder / "experiments-2.token"
        self.run_add("--replace", "--lab")
        registry = ClientRegistry(self.folder / CLIENTS_FILE)
        self.assertIsNone(registry.identify(old))
        self.assertEqual(registry.identify(self.token_file.read_text().strip()), "ai-lab-experiments")

    def test_a_bad_name_is_refused_before_anything_is_written(self):
        with self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
            add.main(["--state-dir", str(self.folder), "--name", "Bad Name",
                      "--token-file", str(self.token_file)])
        self.assertFalse(self.token_file.exists())
        self.assertFalse((self.folder / CLIENTS_FILE).exists())


if __name__ == "__main__":
    unittest.main()
