"""The image bridge against a ComfyUI process: a stand-in one, started and stopped as the real one is.

`support/comfyui_stand_in.py` answers the calls the bridge makes and writes
each down. The bridge's own process handling, its waits, its upload and its
reading of the images run as in service; only ComfyUI's work (what a model
draws) is not there.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

from ai_lab.comfyui_templates import for_model
from ai_lab.images import comfyui_server as bridge
from tests.support import temporary

STAND_IN = Path(__file__).resolve().parents[1] / "support" / "comfyui_stand_in.py"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class StandInComfy(unittest.TestCase):
    """A bridge Backend over a running stand-in ComfyUI, closed when the test ends."""

    def start(self, timeout: float = 30.0, **environment: str) -> bridge.Backend:
        folder = temporary.folder(self)
        self.log = folder / "comfy.log"
        with mock.patch.dict(os.environ, {"AI_LAB_TEST_COMFY_LOG": str(self.log), **environment}):
            backend = bridge.Backend(bridge.ComfyLaunch(
                sys.executable, str(STAND_IN), [str(folder)], folder / "state", free_port(),
                timeout=timeout))
        self.addCleanup(backend.close)
        return backend

    def calls(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]


class BackendTests(StandInComfy):
    def test_an_edit_uploads_its_image_fills_the_marker_and_reads_back_the_result(self):
        backend = self.start()
        workflow = {"1": {"inputs": {"image": "__AI_LAB_INPUT__", "steps": 4}}}
        answer = backend.generate({"workflow": workflow,
                                   "image_base64": base64.b64encode(b"input-image-bytes").decode()})
        self.assertEqual(answer["data"][0]["mime_type"], "image/png")
        self.assertTrue(base64.b64decode(answer["data"][0]["b64_json"]).startswith(b"\x89PNG"))
        calls = self.calls()
        self.assertTrue(any(call.get("has_image") for call in calls), "the image was not uploaded")
        prompt = next(call["prompt"] for call in calls if "prompt" in call)
        self.assertEqual(prompt["1"]["inputs"]["image"], "input-1.png")
        self.assertEqual(workflow["1"]["inputs"]["image"], "__AI_LAB_INPUT__",
                         "the request's own workflow was changed")
        self.assertIn("filename=out.png", next(call["view"] for call in calls if "view" in call))

    def test_comfyui_is_started_with_its_port_its_folders_and_no_more(self):
        backend = self.start()
        argv = self.calls()[0]["argv"]
        self.assertEqual(argv[argv.index("--port") + 1], backend.base.rsplit(":", 1)[1])
        self.assertTrue(argv[argv.index("--output-directory") + 1].endswith("state/output"))
        self.assertNotIn("--lowvram", argv)

    def test_a_job_past_its_limit_is_interrupted(self):
        backend = self.start(timeout=0.3)
        with self.assertRaisesRegex(TimeoutError, "timed out"):
            backend.generate({"workflow": {"1": "__HANG__"}})
        self.assertIn({"interrupt": True}, self.calls())

    def test_a_job_that_saves_no_image_is_an_error(self):
        backend = self.start()
        with self.assertRaisesRegex(RuntimeError, "without an image output"):
            backend.generate({"workflow": {"1": "__NO_IMAGE__"}})

    def test_close_stops_comfyui_and_a_second_close_does_nothing(self):
        backend = self.start()
        backend.close()
        self.assertIsNotNone(backend.process.poll())
        backend.close()

    def test_a_comfyui_that_exits_while_starting_is_said(self):
        with self.assertRaisesRegex(RuntimeError, "exited during startup"):
            self.start(AI_LAB_TEST_COMFY_EXIT="1")

    def test_an_answer_that_is_not_json_is_refused_where_json_is_needed(self):
        backend = self.start()
        with mock.patch.object(backend, "request", return_value=b"<html>"), \
                self.assertRaisesRegex(RuntimeError, "something other than JSON"):
            backend.json("GET", "/history/p1")


class HandlerTests(StandInComfy):
    """AI-Lab's calls to the bridge, over HTTP, with the stand-in ComfyUI behind it."""

    def setUp(self):
        backend = self.start(timeout=0.3)
        handler = type("Bound", (bridge.Handler,), {"backend": backend, "model_name": "flux-dev"})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        quiet = mock.patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def call(self, path: str, payload: Any = None) -> tuple[int, dict]:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.base + path, data=data,
                                         method="GET" if data is None else "POST")
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, json.load(answer)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def test_a_generation_comes_back_as_images(self):
        status, body = self.call("/v1/images/generations", {"workflow": {"1": "draw"}})
        self.assertEqual(status, 200)
        self.assertEqual(len(body["data"]), 1)

    def test_the_cancel_button_interrupts_the_running_job(self):
        self.assertEqual(self.call("/api/jobs/current/cancel", {}), (200, {"ok": True}))
        self.assertIn({"interrupt": True}, self.calls())

    def test_a_failed_job_and_a_bad_request_are_400_with_the_reason(self):
        status, body = self.call("/v1/images/edits", {"workflow": {"1": "__NO_IMAGE__"}})
        self.assertEqual((status, body["error"]["type"]), (400, "RuntimeError"))
        status, body = self.call("/v1/images/generations", {"no": "workflow"})
        self.assertEqual((status, body["error"]["type"]), (400, "KeyError"))

    def test_the_model_is_listed_under_its_name_and_other_paths_are_not_found(self):
        status, body = self.call("/v1/models")
        self.assertEqual((status, [item["id"] for item in body["data"]]), (200, ["flux-dev"]))
        self.assertEqual(self.call("/v1/chat/completions", {})[0], 404)


class MainTests(unittest.TestCase):
    def test_the_bridge_starts_its_comfyui_on_the_editor_port_and_stops_it_on_a_signal(self):
        argv = ["bridge", "--comfyui", "/opt/comfyui/main.py", "--model-root", "/models/a",
                "--extra-model-root", "/models/b", "--name", "flux-dev", "--port", "8170",
                "--ui-port", "9170", "--lowvram"]
        handlers: dict = {}
        with mock.patch.object(bridge, "Backend") as backend, \
                mock.patch.object(bridge, "ThreadingHTTPServer") as server, \
                mock.patch.object(bridge.atexit, "register") as at_exit, \
                mock.patch.object(bridge.signal, "signal", side_effect=handlers.__setitem__), \
                mock.patch.object(sys, "argv", argv):
            bridge.main()
        launch = backend.call_args.args[0]
        self.assertEqual((launch.comfyui, launch.model_roots, launch.port, launch.vram_mode),
                         ("/opt/comfyui/main.py", ["/models/a", "/models/b"], 9170, "low"))
        self.assertTrue(launch.state.name.endswith("8170"), "the state folder is not the bridge's own")
        self.assertEqual(launch.ui_workflow, for_model("flux-dev"))
        at_exit.assert_called_once_with(backend.return_value.close)
        address, handler = server.call_args.args
        self.assertEqual((address, handler.model_name), (("127.0.0.1", 8170), "flux-dev"))
        server.return_value.serve_forever.assert_called_once_with()
        with self.assertRaises(SystemExit):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
        backend.return_value.close.assert_called()


if __name__ == "__main__":
    unittest.main()
