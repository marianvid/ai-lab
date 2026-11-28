import sys
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest import mock

from ai_lab.network import PAGE_INTERFACES
from ai_lab.speech import server
from ai_lab.speech.contract import MAX_REQUEST_BYTES, PATH, validate_payload

MODEL = Path("/models/speech/model")


class SpeechRequestTests(unittest.TestCase):
    def test_valid_text_and_defaults(self):
        result = validate_payload({'text': '  Hello  '})
        self.assertEqual(result['text'], 'Hello')
        self.assertEqual(result['language'], 'Auto')

    def test_invalid_text_and_fields_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'text must contain'):
            validate_payload({'text': ' '})
        with self.assertRaisesRegex(ValueError, 'text must contain'):
            validate_payload({'text': None})        # audit L55: not "None"
        with self.assertRaisesRegex(ValueError, 'Unknown speech fields'):
            validate_payload({'text': 'Hello', 'command': 'run'})


class Launch:
    """An upstream editor that records how it was queued and launched."""

    def __init__(self):
        self.queued, self.launched = None, None

    def queue(self, **options):
        self.queued = options
        return self

    def launch(self, **options):
        self.launched = options


class MainTests(unittest.TestCase):
    """The speech engine's process: which backend its arguments build, and where it answers."""

    def run_main(self, *argv):
        """`main()` with these arguments; the backends, editors and server are stand-ins."""
        made: dict[str, Any] = {}
        with ExitStack() as stack:
            for name in ("QwenTtsBackend", "KokoroBackend", "VoxCpmBackend", "HiggsLocalBackend"):
                made[name] = stack.enter_context(mock.patch.object(server, name))
            for name in ("launch_native_qwen_ui", "launch_native_kokoro_ui",
                         "launch_native_voxcpm_ui", "serve"):
                made[name] = stack.enter_context(mock.patch.object(server, name))
            made["playground"] = stack.enter_context(
                mock.patch("ai_lab.speech.higgs_playground.serve"))
            stack.enter_context(mock.patch.object(sys, "argv", ["speech", *argv]))
            stack.enter_context(mock.patch("sys.stderr"))
            server.main()
        return made

    def refused(self, *argv):
        with self.assertRaises(SystemExit) as caught:
            self.run_main(*argv)
        self.assertEqual(caught.exception.code, 2)

    def test_qwen_is_built_in_its_mode_with_its_editor_and_answers_the_speech_path(self):
        made = self.run_main("--backend", "qwen", "--model-path", str(MODEL), "--mode",
                             "voice-design", "--port", "9001", "--ui-port", "9101")
        made["QwenTtsBackend"].assert_called_once_with(MODEL, "voice-design")
        backend = made["QwenTtsBackend"].return_value
        made["launch_native_qwen_ui"].assert_called_once_with(backend, MODEL, 9101)
        made["serve"].assert_called_once_with(backend, 9001, max_body_bytes=MAX_REQUEST_BYTES,
                                              request_path=PATH, noun="speech")

    def test_kokoro_gets_its_language_voice_and_repository(self):
        made = self.run_main("--backend", "kokoro", "--model-path", str(MODEL),
                             "--language-code", "a", "--default-voice", "af_heart",
                             "--repo-id", "hexgrad/Kokoro-82M", "--port", "9002",
                             "--ui-port", "9102")
        made["KokoroBackend"].assert_called_once_with(MODEL, "a", "af_heart", "hexgrad/Kokoro-82M")
        # Kokoro's editor reads the folder holding the model, not the file.
        made["launch_native_kokoro_ui"].assert_called_once_with(
            made["KokoroBackend"].return_value, MODEL.parent, 9102)

    def test_voxcpm_takes_its_guidance_and_steps_as_numbers(self):
        made = self.run_main("--backend", "voxcpm", "--model-path", str(MODEL),
                             "--cfg-value", "1.5", "--inference-timesteps", "12",
                             "--port", "9003", "--ui-port", "9103")
        made["VoxCpmBackend"].assert_called_once_with(MODEL, 1.5, 12)

    def test_higgs_batches_and_serves_the_playground_from_the_model_it_holds(self):
        made = self.run_main("--backend", "higgs", "--model-path", str(MODEL), "--max-batch", "4",
                             "--batch-window-ms", "250", "--port", "9004", "--ui-port", "9104")
        made["HiggsLocalBackend"].assert_called_once_with(MODEL, 4, 250)
        made["playground"].assert_called_once_with(made["HiggsLocalBackend"].return_value, 9104)

    def test_what_a_backend_needs_is_refused_before_anything_loads(self):
        cases = {
            "no editor port": ("--backend", "voxcpm", "--model-path", str(MODEL), "--port", "1"),
            "Qwen without a mode": ("--backend", "qwen", "--model-path", str(MODEL),
                                    "--port", "1", "--ui-port", "2"),
            "Kokoro without its voice": ("--backend", "kokoro", "--model-path", str(MODEL),
                                         "--language-code", "a", "--port", "1", "--ui-port", "2"),
            "an unknown mode": ("--backend", "qwen", "--model-path", str(MODEL), "--mode", "sing",
                                "--port", "1", "--ui-port", "2"),
        }
        for case, argv in cases.items():
            with self.subTest(case):
                self.refused(*argv)


class EditorTests(unittest.TestCase):
    """Each upstream editor is given the model already loaded, on the page interfaces."""

    def installed(self, name: str, **parts) -> Any:
        module: Any = types.ModuleType(name)
        for key, value in parts.items():
            setattr(module, key, value)
        return mock.patch.dict(sys.modules, {name: module})

    def assert_on_the_page_port(self, page: Launch, port: int):
        assert page.launched is not None
        self.assertEqual((page.launched["server_name"], page.launched["server_port"]),
                         (PAGE_INTERFACES, port))
        self.assertFalse(page.launched["share"])
        self.assertTrue(page.launched["prevent_thread_lock"], "the editor would block the engine")

    def test_qwens_editor_is_built_on_the_resident_model(self):
        page, asked = Launch(), []

        def build_demo(model, path, options):
            asked.append((model, path, options))
            return page
        backend = types.SimpleNamespace(model="resident model")
        with self.installed("qwen_tts.cli.demo", build_demo=build_demo):
            server.launch_native_qwen_ui(backend, MODEL, 9101)  # type: ignore[arg-type]
        self.assertEqual(asked, [("resident model", str(MODEL), {})])
        self.assertEqual(page.queued, {"default_concurrency_limit": 1})
        self.assert_on_the_page_port(page, 9101)

    def test_voxcpms_editor_holds_the_resident_model_not_a_second_copy(self):
        page, demos = Launch(), []

        class Demo:
            def __init__(self, model_id):
                self.model_id, self.voxcpm_model = model_id, None
                demos.append(self)
        upstream = {"VoxCPMDemo": Demo, "create_demo_interface": lambda demo: page,
                    "I18N": "i18n", "_APP_THEME": "theme", "_CUSTOM_CSS": "css"}
        backend = types.SimpleNamespace(model="resident model")
        with self.installed("ai_lab.vendor.voxcpm_upstream.app", **upstream), \
                mock.patch("ai_lab.vendor.voxcpm_upstream.app", create=True,
                           new=sys.modules["ai_lab.vendor.voxcpm_upstream.app"]):
            server.launch_native_voxcpm_ui(backend, MODEL, 9103)  # type: ignore[arg-type]
        self.assertEqual((demos[0].model_id, demos[0].voxcpm_model), (str(MODEL), "resident model"))
        self.assertEqual(page.queued, {"max_size": 10, "default_concurrency_limit": 1})
        self.assert_on_the_page_port(page, 9103)

    def test_kokoros_editor_is_made_on_the_backend(self):
        page, asked = Launch(), []

        def create_demo(backend, path):
            asked.append((backend, path))
            return page
        backend = object()
        with self.installed("ai_lab.vendor.kokoro_upstream.app", create_demo=create_demo), \
                mock.patch("ai_lab.vendor.kokoro_upstream.app", create=True,
                           new=sys.modules["ai_lab.vendor.kokoro_upstream.app"]):
            server.launch_native_kokoro_ui(backend, MODEL, 9102)  # type: ignore[arg-type]
        self.assertEqual(asked, [(backend, MODEL)])
        self.assert_on_the_page_port(page, 9102)


if __name__ == "__main__":
    unittest.main()
