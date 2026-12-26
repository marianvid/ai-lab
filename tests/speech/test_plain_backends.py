"""The plain speech backends built by their real constructors, with each runtime replaced.

Each runtime stand-in records what it was built with and what it was asked,
and answers a few samples; `tests/support/stand_ins.py` replaces torch and
soundfile. What is checked: the contract's refusals, each engine's knobs and
their ranges, cloning, and what the answer says was used.
"""
import base64
import hashlib
import io
import shutil
import tempfile
import types
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from ai_lab.speech.plain import dots_backend as dots_backend
from ai_lab.speech.plain import fireredtts3_backend as fireredtts3_backend
from ai_lab.speech.plain import neutts_backend as neutts_backend
from ai_lab.speech.plain import omnivoice_backend as omnivoice_backend
from ai_lab.speech.plain import piper_backend as piper_backend
from tests.support import stand_ins

CLIP = stand_ins.wav_bytes(0.5)
CLIP_B64 = base64.b64encode(CLIP).decode()


def rate_of(answer: dict) -> int:
    with wave.open(io.BytesIO(base64.b64decode(answer["data"][0]["b64_wav"]))) as audio:
        return audio.getframerate()


class Backends(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.torch: Any = stand_ins.torch()
        soundfile: Any = stand_ins.soundfile()
        soundfile.read = lambda source, dtype, always_2d: (_Samples(), 8000)
        self.soundfile = soundfile

    def install(self, **modules):
        patch = stand_ins.installed(torch=self.torch, soundfile=self.soundfile, **modules)
        patch.start()
        self.addCleanup(patch.stop)

    def folder(self, name: str, *files: str) -> Path:
        path = self.root / name
        for file in files:
            (path / file).parent.mkdir(parents=True, exist_ok=True)
            (path / file).write_text("{}")
        path.mkdir(exist_ok=True)
        return path


class _Samples:
    """What soundfile.read returns: samples with a mean over channels."""

    def mean(self, axis):
        return [0.0, 0.1]


# -- Piper ------------------------------------------------------------------------------------

class Samples(list):
    """A numpy array as far as the Piper backend uses one."""

    def astype(self, _dtype):
        return self


def numpy() -> types.ModuleType:
    """The three numpy names the Piper backend uses (the manager has no numpy)."""
    return stand_ins.package(
        "numpy", float32="float32",
        zeros=lambda count, dtype=None: Samples([0.0] * count),
        concatenate=lambda parts: Samples(value for part in parts for value in part))


class PiperVoice:
    def __init__(self, path):
        self.path = path
        self.config = SimpleNamespace(sample_rate=22050, length_scale=1.0, noise_scale=0.667,
                                      noise_w_scale=0.8)
        self.asked: list[tuple[str, dict]] = []

    @classmethod
    def load(cls, path):
        return cls(path)

    def synthesize(self, text, syn_config):
        self.asked.append((text, syn_config.values))
        return [SimpleNamespace(audio_float_array=Samples([0.1] * 4))]


class SynthesisConfig:
    def __init__(self, **values):
        self.values = values


class PiperTests(Backends):
    def setUp(self):
        super().setUp()
        self.install(piper=stand_ins.package("piper", PiperVoice=PiperVoice,
                                             SynthesisConfig=SynthesisConfig),
                     numpy=numpy())
        path = self.folder("liana", "voices/liana-high/ro_RO-liana-high.onnx",
                           "voices/liana-medium/ro_RO-liana-medium.onnx")
        front_end = ("def prepare(text):\n"
                     "    return [part.strip() + '.' for part in text.split('.') if part.strip()]\n")
        (path / "ro_text.py").write_text(front_end)
        reviewed = mock.patch.object(piper_backend, "FRONT_END_SHA256",
                                     hashlib.sha256(front_end.encode()).hexdigest())
        reviewed.start()
        self.addCleanup(reviewed.stop)
        self.backend = piper_backend.PiperBackend(path, "liana-high")

    def test_every_voice_of_the_folder_is_loaded_and_the_default_speaks(self):
        self.assertEqual(sorted(self.backend.voices), ["liana-high", "liana-medium"])
        answer = self.backend.generate({"text": "Bună seara. Ce mai faceți."})
        self.assertEqual(answer["speaker"], "liana-high")
        asked = self.backend.voices["liana-high"].asked
        self.assertEqual([text for text, _ in asked], ["Bună seara.", "Ce mai faceți."],
                         "the folder's own front-end split the text")
        self.assertEqual(answer["settings"],
                         {"length_scale": 1.0, "noise_scale": 0.667, "noise_w_scale": 0.8})
        self.assertEqual(rate_of(answer), 22050)

    def test_a_voice_and_knobs_from_the_request(self):
        answer = self.backend.generate({"text": "Salut", "speaker": "liana-medium",
                                        "length_scale": 1.2})
        self.assertEqual(answer["speaker"], "liana-medium")
        self.assertEqual(self.backend.voices["liana-medium"].asked[0][1]["length_scale"], 1.2)

    def test_what_piper_cannot_honour_is_refused(self):
        for body in ({"text": "a", "speaker": "nobody"}, {"text": "a", "speaker": "../x"},
                     {"text": "a", "seed": 1}, {"text": "a", "reference_audio": CLIP_B64},
                     {"text": "a", "instruction": "calm"}, {"text": "a", "language": "English"},
                     {"text": "a", "length_scale": 3}, {"text": "a", "noise_scale": "x"}):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.backend.generate(body)

    def test_the_plain_host_builds_it_and_refuses_it_without_a_default_voice(self):
        import argparse

        from ai_lab.speech.plain import server as plain_server

        self.assertEqual(set(plain_server._BUILDERS),
                         {"piper", "omnivoice", "dots", "fireredtts3", "neutts"})
        parser = argparse.ArgumentParser()
        args = argparse.Namespace(model_path=self.root / "liana", default_voice="liana-medium")
        built: Any = plain_server._BUILDERS["piper"](args, parser)
        self.assertEqual(built.default_voice, "liana-medium")
        with self.assertRaises(SystemExit):
            plain_server._BUILDERS["piper"](argparse.Namespace(model_path=self.root / "liana",
                                                               default_voice=None), parser)

    def test_a_front_end_other_than_the_reviewed_one_is_not_imported(self):
        (self.root / "liana" / "ro_text.py").write_text("raise SystemExit('ran unread code')\n")
        backend = piper_backend.PiperBackend(self.root / "liana", "liana-high")
        backend.generate({"text": "Bună seara. Ce mai faceți."})
        self.assertEqual([text for text, _ in backend.voices["liana-high"].asked],
                         ["Bună seara. Ce mai faceți."], "the text is read as it is")

    def test_a_folder_without_voices_or_the_default_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no voices"):
            piper_backend.PiperBackend(self.folder("empty"), "liana-high")
        with self.assertRaisesRegex(ValueError, "default voice"):
            piper_backend.PiperBackend(self.root / "liana", "absent")


# -- OmniVoice ----------------------------------------------------------------------------------

class OmniVoice:
    built: dict = {}
    asked: list = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.built = {"path": path, **kwargs}
        cls.asked = []
        return cls()

    def generate(self, **kwargs):
        reference = kwargs.get("ref_audio")
        self.asked.append({**kwargs, "ref_bytes": Path(reference).read_bytes() if reference else None})
        return [stand_ins.Tensor([0.0, 0.1])]


class OmniVoiceTests(Backends):
    def setUp(self):
        super().setUp()
        self.install(omnivoice=stand_ins.package("omnivoice", OmniVoice=OmniVoice))
        self.backend = omnivoice_backend.OmniVoiceBackend(
            self.folder("omnivoice", "config.json"), "Romanian")

    def test_it_clones_with_the_clip_its_text_the_seed_and_the_knobs(self):
        answer = self.backend.generate({"text": "Bună", "seed": 5, "reference_audio": CLIP_B64,
                                        "reference_text": "Salut", "num_step": 16})
        asked, = OmniVoice.asked
        self.assertEqual((asked["text"], asked["language"], asked["ref_text"], asked["num_step"]),
                         ("Bună", "ro", "Salut", 16))
        self.assertEqual(asked["ref_bytes"], CLIP)
        self.assertEqual(self.torch.seeds, [5])
        self.assertEqual((answer["seed"], answer["settings"]), (5, {"num_step": 16}))
        self.assertEqual(rate_of(answer), 24000)

    def test_an_instruction_designs_a_voice_and_english_can_be_asked(self):
        self.backend.generate({"text": "Hi", "instruction": "female, low pitch",
                               "language": "English"})
        asked, = OmniVoice.asked
        self.assertEqual((asked["instruct"], asked["language"]), ("female, low pitch", "en"))
        self.assertNotIn("ref_audio", asked)

    def test_it_is_built_on_the_cpu_in_full_precision_when_there_is_no_gpu(self):
        self.assertEqual((OmniVoice.built["device_map"], OmniVoice.built["dtype"]),
                         ("cpu", "float32"))

    def test_what_omnivoice_cannot_honour_is_refused(self):
        for body in ({"text": "a", "speaker": "x"}, {"text": "a", "language": "Klingon"},
                     {"text": "a", "speed": 9}, {"text": "a", "num_step": 1.5}):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.backend.generate(body)
        with self.assertRaisesRegex(ValueError, "absent"):
            omnivoice_backend.OmniVoiceBackend(self.folder("none"), "Romanian")


# -- dots.tts -----------------------------------------------------------------------------------

def _refuse_without_cuda(cls, precision):
    raise RuntimeError("CUDA is not available")


class DotsTtsRuntime:
    _check_torch_env: Any   # given per test, as the real class has it
    built: dict
    device: Any
    asked: list

    @classmethod
    def from_pretrained(cls, path, precision):
        runtime = cls()
        runtime._check_torch_env(precision)
        runtime.built = {"path": path, "precision": precision}
        runtime.device = "cpu"
        runtime.asked = []
        return runtime

    def generate(self, **kwargs):
        self.asked.append({**kwargs, "prompt_bytes": Path(kwargs["prompt_audio_path"]).read_bytes()})
        return {"audio": stand_ins.Tensor([0.0, 0.2]), "sample_rate": 48000}


class DotsTests(Backends):
    def setUp(self):
        super().setUp()
        self.seeds: list[int] = []
        runtime: Any = types.ModuleType("dots_tts.runtime")
        runtime.DotsTtsRuntime = type("DotsTtsRuntime", (DotsTtsRuntime,), {
            "_check_torch_env": classmethod(_refuse_without_cuda)})
        self.runtime_class = runtime.DotsTtsRuntime
        util: Any = types.ModuleType("dots_tts.utils.util")
        util.seed_everything = self.seeds.append
        self.install(**{"dots_tts": stand_ins.package("dots_tts"), "dots_tts.runtime": runtime,
                        "dots_tts.utils": stand_ins.package("dots_tts.utils"),
                        "dots_tts.utils.util": util})
        self.backend = dots_backend.DotsBackend(self.folder("dots", "config.json"), "Romanian")

    def test_its_cuda_check_is_skipped_and_it_runs_in_full_precision(self):
        self.assertEqual(self.backend.runtime.built["precision"], "float32")

    def test_a_dots_without_its_cuda_check_stops_the_load(self):
        del self.runtime_class._check_torch_env
        with self.assertRaisesRegex(RuntimeError, "0.3.1"):
            dots_backend.DotsBackend(self.root / "dots", "Romanian")

    def test_it_clones_with_the_defaults_and_the_knobs_sent(self):
        answer = self.backend.generate({"text": "Bună", "seed": 3, "reference_audio": CLIP_B64,
                                        "reference_text": "Salut", "num_steps": 20})
        asked, = self.backend.runtime.asked
        self.assertEqual((asked["text"], asked["prompt_text"], asked["language"]),
                         ("Bună", "Salut", "ro"))
        self.assertEqual(asked["prompt_bytes"], CLIP)
        self.assertEqual(self.seeds, [3])
        self.assertEqual(answer["settings"],
                         {"num_steps": 20, "guidance_scale": 1.2, "speaker_scale": 1.5})
        self.assertEqual(rate_of(answer), 48000)

    def test_without_a_clip_or_with_what_it_cannot_honour_it_refuses(self):
        for body in ({"text": "a"}, {"text": "a", "speaker": "x", "reference_audio": CLIP_B64},
                     {"text": "a", "reference_audio": CLIP_B64, "guidance_scale": -1}):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.backend.generate(body)


# -- FireRedTTS3 --------------------------------------------------------------------------------

class FireRedTTS3:
    def __init__(self, path, **frontend):
        self.built = {"path": path, **frontend}
        self.asked: list[dict] = []

    def generate(self, **kwargs):
        self.asked.append(kwargs)
        return stand_ins.Tensor([0.0, 0.3]), 24000


class FireRedTests(Backends):
    def setUp(self):
        super().setUp()
        self.torch.from_numpy = lambda samples: SimpleNamespace(unsqueeze=lambda dim: ("prompt", samples))
        core: Any = types.ModuleType("fireredtts3.core")
        core.FireRedTTS3 = FireRedTTS3
        self.install(**{"fireredtts3": stand_ins.package("fireredtts3"), "fireredtts3.core": core})
        self.path = self.folder("fireredtts3", "fireredtts3_base/config.json")
        self.backend = fireredtts3_backend.FireRedTts3Backend(self.path, "Romanian")

    def test_it_is_built_without_any_text_frontend(self):
        self.assertEqual(self.backend.tts.built, {"path": str(self.path), "use_fasttext": False,
                                                   "use_wetext": False, "use_llm_tn": False})

    def test_it_clones_with_upstreams_seed_when_none_is_sent(self):
        answer = self.backend.generate({"text": "Bună", "reference_audio": CLIP_B64,
                                        "reference_text": "Salut", "inference_cfg": 3.0})
        asked, = self.backend.tts.asked
        self.assertEqual((asked["language"], asked["prompt_text"], asked["prompt_audio_sr"],
                          asked["do_tn"], asked["seed"], asked["inference_cfg"],
                          asked["n_timesteps"]),
                         ("Romanian", "Salut", 8000, False, 1234, 3.0, 10))
        self.assertEqual((answer["seed"], answer["settings"]),
                         (1234, {"n_timesteps": 10, "inference_cfg": 3.0}))

    def test_without_a_clip_and_its_text_it_refuses(self):
        for body in ({"text": "a"}, {"text": "a", "reference_audio": CLIP_B64},
                     {"text": "a", "reference_audio": CLIP_B64, "reference_text": "b",
                      "n_timesteps": 0}):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.backend.generate(body)

    def test_it_needs_its_base_folder_and_a_default_language(self):
        with self.assertRaisesRegex(ValueError, "fireredtts3_base"):
            fireredtts3_backend.FireRedTts3Backend(self.folder("empty"), "Romanian")
        with self.assertRaisesRegex(ValueError, "default language"):
            fireredtts3_backend.FireRedTts3Backend(self.path, "Auto")


# -- NeuTTS -------------------------------------------------------------------------------------

class NeuTTS:
    def __init__(self, **built):
        self.built = built
        self.encoded: list[bytes] = []
        self.asked: list[tuple] = []

    def encode_reference(self, path):
        self.encoded.append(Path(path).read_bytes())
        return f"codes-{len(self.encoded)}"

    def infer(self, text, codes, ref_text, **knobs):
        self.asked.append((text, codes, ref_text, knobs))
        return [0.0, 0.1]


class NeuTtsTests(Backends):
    def setUp(self):
        super().setUp()
        self.install(neutts=stand_ins.package("neutts", NeuTTS=NeuTTS))
        self.path = self.folder("neutts-ro", "checkpoint-370000/config.json")
        self.backend = neutts_backend.NeuTtsBackend(self.path, "ro")

    def test_the_checkpoint_is_the_backbone_and_the_codec_is_named(self):
        built = self.backend.tts.built
        self.assertEqual(built["backbone_repo"], str(self.path / "checkpoint-370000"))
        self.assertEqual((built["codec_repo"], built["language"]), ("neuphonic/neucodec", "ro"))

    def test_a_voice_is_encoded_once_and_the_knobs_reach_the_line(self):
        body = {"text": "Bună", "reference_audio": CLIP_B64, "reference_text": "Salut",
                "seed": 9, "temperature": 0.7}
        first = self.backend.generate(body)
        self.backend.generate({**body, "text": "Seara"})
        self.assertEqual(self.backend.tts.encoded, [CLIP])
        self.assertEqual(self.backend.tts.asked[1],
                         ("Seara", "codes-1", "Salut", {"temperature": 0.7, "top_k": 50}))
        self.assertEqual(self.torch.seeds, [9, 9])
        self.assertEqual(first["settings"], {"temperature": 0.7, "top_k": 50})

    def test_without_a_clip_and_its_text_or_in_another_language_it_refuses(self):
        for body in ({"text": "a"}, {"text": "a", "reference_audio": CLIP_B64},
                     {"text": "a", "reference_audio": CLIP_B64, "reference_text": "b",
                      "language": "English"},
                     {"text": "a", "reference_audio": CLIP_B64, "reference_text": "b", "top_k": 0}):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.backend.generate(body)

    def test_a_folder_with_no_or_two_checkpoints_is_refused(self):
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            neutts_backend.NeuTtsBackend(self.folder("empty"), "ro")
        self.folder("neutts-ro", "checkpoint-1/config.json")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            neutts_backend.NeuTtsBackend(self.path, "ro")


if __name__ == "__main__":
    unittest.main()
