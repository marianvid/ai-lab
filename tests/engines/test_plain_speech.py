"""The plain speech engines: their plans, forms and knobs."""
import unittest

from ai_lab.engines.speech._plain import PlainSpeechEngine
from ai_lab.engines.speech.dots import DotsEngine
from ai_lab.engines.speech.fireredtts3 import FireRedTts3Engine
from ai_lab.engines.speech.neutts import NeuTtsEngine
from ai_lab.engines.speech.omnivoice import OmniVoiceEngine
from ai_lab.engines.speech.piper import PiperEngine
from ai_lab.speech.plain import dots_backend as dots_backend
from ai_lab.speech.plain import fireredtts3_backend as fireredtts3_backend
from ai_lab.speech.plain import neutts_backend as neutts_backend
from ai_lab.speech.plain import omnivoice_backend as omnivoice_backend
from ai_lab.speech.plain import piper_backend as piper_backend
from ai_lab.types import Format, ModelFile, ModelSet, Task


def model(name: str) -> ModelSet:
    return ModelSet(id=f"audio-tts/{name}", name=name, format=Format.SAFETENSORS,
                    task=Task.SPEECH_SYNTHESIS, entrypoint=f"/models/{name}",
                    files=(ModelFile("model.safetensors", 1024 * 1024 * 1024),))


# Each engine, the options its model is configured with, and its backend's module.
CASES = {
    "piper": (PiperEngine, {"default_voice": "liana-high", "memory_reservation_mb": 1000},
              piper_backend),
    "omnivoice": (OmniVoiceEngine, {"default_language": "Romanian",
                                    "memory_reservation_mb": 5000}, omnivoice_backend),
    "dots": (DotsEngine, {"default_language": "Romanian", "memory_reservation_mb": 18000},
             dots_backend),
    "fireredtts3": (FireRedTts3Engine, {"default_language": "Romanian",
                                        "memory_reservation_mb": 17000}, fireredtts3_backend),
    "neutts": (NeuTtsEngine, {"language": "ro", "memory_reservation_mb": 9000}, neutts_backend),
}


def built(engine_id: str):
    cls, options, _ = CASES[engine_id]
    return cls(binary="/runtime/python", model_options={"voice-model": dict(options)})


class PlainSpeechEngineTests(unittest.TestCase):
    def test_each_plan_runs_its_backend_on_the_speech_host_with_its_options(self):
        flags = {"piper": ("--default-voice", "liana-high"),
                 "omnivoice": ("--default-language", "Romanian"),
                 "dots": ("--default-language", "Romanian"),
                 "fireredtts3": ("--default-language", "Romanian"),
                 "neutts": ("--language", "ro")}
        for engine_id, (flag, value) in flags.items():
            with self.subTest(engine_id):
                plan = built(engine_id).plan(model("voice-model"), 8126, {})
                argv = plan.argv
                self.assertEqual(argv[argv.index("--backend") + 1], engine_id)
                self.assertTrue(argv[1].endswith("speech/plain/server.py"))
                self.assertEqual(argv[argv.index("--port") + 1], "8126")
                self.assertEqual(argv[argv.index(flag) + 1], value)
                self.assertNotIn("--ui-port", argv, "a plain engine has no editor page")
                self.assertNotIn("--memory-reservation-mb", argv)
                self.assertEqual(plan.env["HF_HUB_OFFLINE"], "1")

    def test_fireredtts3_names_its_device(self):
        plan = built("fireredtts3").plan(model("voice-model"), 8129, {})
        self.assertEqual(plan.env["FIREREDTTS3_DEVICE"], "mps")
        engine = built("fireredtts3")
        engine.model_options["voice-model"]["device"] = "cpu"
        self.assertEqual(engine.plan(model("voice-model"), 8129, {}).env["FIREREDTTS3_DEVICE"],
                         "cpu")

    def test_the_memory_reserved_is_the_configured_one(self):
        for engine_id, (_, options, _) in CASES.items():
            with self.subTest(engine_id):
                self.assertEqual(built(engine_id).needs_mb(model("voice-model"), {}, 0),
                                 options["memory_reservation_mb"])

    def test_a_model_not_configured_or_without_its_required_option_is_refused(self):
        for engine_id in CASES:
            with self.subTest(engine_id):
                engine = built(engine_id)
                self.assertFalse(engine.supports(model("other-model")))
                with self.assertRaises(ValueError):
                    engine.plan(model("other-model"), 8126, {})
        for engine_id, option in (("piper", "default_voice"), ("neutts", "language")):
            with self.subTest(engine_id, missing=option):
                engine = built(engine_id)
                del engine.model_options["voice-model"][option]
                with self.assertRaisesRegex(ValueError, option):
                    engine.plan(model("voice-model"), 8126, {})

    def test_the_form_names_the_same_knobs_as_the_backend(self):
        for engine_id, (_, _, backend) in CASES.items():
            with self.subTest(engine_id):
                engine = built(engine_id)
                self.assertEqual(engine.knobs, backend.KNOBS)
                form = engine.speech_form("voice-model")
                self.assertEqual(set(form["knobs"]), set(backend.KNOBS))
                for name, (kind, lowest, highest) in backend.KNOBS.items():
                    self.assertEqual(form["knobs"][name],
                                     {"type": kind.__name__, "min": lowest, "max": highest})

    def test_the_forms_say_who_clones_and_who_needs_a_clip(self):
        forms = {engine_id: built(engine_id).speech_form("voice-model") for engine_id in CASES}
        self.assertEqual({k for k, f in forms.items() if f["reference_supported"]},
                         {"omnivoice", "dots", "fireredtts3", "neutts"})
        self.assertEqual({k for k, f in forms.items() if f["reference_required"]},
                         {"dots", "fireredtts3", "neutts"})
        self.assertEqual({k for k, f in forms.items() if f["speaker_visible"]}, {"piper"})
        self.assertEqual({k for k, f in forms.items() if f["instruction_visible"]}, {"omnivoice"})
        self.assertFalse(forms["piper"]["seed_supported"])

    def test_a_plain_engine_with_no_knobs_offers_none_and_passes_only_named_options(self):
        class Bare(PlainSpeechEngine):
            id, display_name, backend = "bare", "Bare", "bare"

        engine = Bare(binary="/runtime/python",
                      model_options={"voice-model": {"memory_reservation_mb": 10, "x": 1}})
        self.assertEqual(engine.speech_form("voice-model")["knobs"], {})
        self.assertNotIn("--x", engine.plan(model("voice-model"), 8131, {}).argv)


if __name__ == "__main__":
    unittest.main()
