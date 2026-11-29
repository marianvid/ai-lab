"""The audio engine process's own rules, through its backends' constructors and its HTTP host.

Which device a backend picks, which checkpoint it restores, how each NeMo
family is told the language, what each kind of backend answers to an upload,
and the voice detector's resampling. The stand-ins are `test_audio_backends`'.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from typing import Any
from unittest import mock

from ai_lab.audio import server
from tests.support import stand_ins, temporary
from tests.test_audio_backends import (NemoModel, PyannotePipeline, checkpoint_folder, multipart,
                                       nemo_modules, torch)


def pyannote(torch_module: Any) -> dict:
    audio = stand_ins.package("pyannote.audio", Pipeline=PyannotePipeline)
    return {"torch": torch_module, "pyannote": stand_ins.package("pyannote", audio=audio),
            "pyannote.audio": audio}


class DeviceTests(unittest.TestCase):
    """A backend uses the accelerator this host has, with the processor as the floor."""

    def device(self, cuda: bool, mps: bool) -> str:
        module = torch()
        module.cuda = types.SimpleNamespace(is_available=lambda: cuda)
        module.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
        with mock.patch.dict(sys.modules, pyannote(module)):
            server.PyannoteBackend("/models/pyannote", "bf16")
        return PyannotePipeline.made[-1].device.type

    def test_cuda_then_apple_silicon_then_the_processor(self):
        self.assertEqual(self.device(cuda=True, mps=True), "cuda")
        self.assertEqual(self.device(cuda=False, mps=True), "mps")
        self.assertEqual(self.device(cuda=False, mps=False), "cpu")


class CheckpointTests(unittest.TestCase):
    def test_a_folder_must_hold_exactly_one_nemo_checkpoint_and_a_file_is_taken_as_it_is(self):
        folder = temporary.folder(self) / "parakeet"
        folder.mkdir()
        with mock.patch.dict(sys.modules, nemo_modules()):
            with self.assertRaisesRegex(RuntimeError, "found 0"):
                server.NemoBackend(str(folder), "bf16")
            (folder / "a.nemo").write_bytes(b"")
            server.NemoBackend(str(folder / "a.nemo"), "bf16")
            self.assertEqual(NemoModel.restored[-1], str(folder / "a.nemo"))
            (folder / "b.nemo").write_bytes(b"")
            with self.assertRaisesRegex(RuntimeError, "found 2"):
                server.NemoBackend(str(folder), "bf16")


class Strict(NemoModel):
    """A family whose `transcribe` names `language` and nothing else."""

    def transcribe(self, paths, language=None):  # type: ignore[override]
        self.transcribed.append((paths, {"language": language}))
        return ["text"]


class OpenEnded(NemoModel):
    """A family whose `transcribe` takes any keyword."""

    def transcribe(self, paths, **options):  # type: ignore[override]
        self.transcribed.append((paths, options))
        return ["text"]


class Nemotron(NemoModel):
    def transcribe(self, paths, target_lang=None):  # type: ignore[override]
        self.transcribed.append((paths, {"target_lang": target_lang}))
        return ["text"]


class LanguageTests(unittest.TestCase):
    """Each NeMo family is told the language its own way, and only what its `transcribe` takes."""

    def asked(self, name: str, model_class: type, language: str | None) -> dict:
        folder = checkpoint_folder(self, name)
        with mock.patch.dict(sys.modules, nemo_modules(model_class)):
            backend = server.NemoBackend(str(folder), "bf16")
            backend.transcribe("talk.wav", language)
        return backend.model.transcribed[-1][1]

    def test_nemotron_takes_a_bcp_47_target_language(self):
        self.assertEqual(self.asked("nemotron-asr", Nemotron, "ro"), {"target_lang": "ro-RO"})
        self.assertEqual(self.asked("nemotron-asr", Nemotron, "de"), {"target_lang": "de"})

    def test_the_others_get_a_plain_language_only_when_named_and_taken(self):
        self.assertEqual(self.asked("parakeet-tdt", Strict, "en"), {"language": "en"})
        self.assertEqual(self.asked("parakeet-tdt", Strict, None), {"language": None})
        self.assertEqual(self.asked("parakeet-tdt", OpenEnded, "en"), {},
                         "a plain language is passed only to a transcribe that names it")


class AnswerTests(unittest.TestCase):
    """What each kind of backend answers to an upload, over the host the process serves."""

    def serve(self, backend) -> str:
        handler = type("Bound", (server.AudioHost,), {"backend": backend, "model_name": "m"})
        host = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=host.serve_forever, daemon=True).start()
        self.addCleanup(host.server_close)
        self.addCleanup(host.shutdown)
        return f"http://127.0.0.1:{host.server_port}{backend.path}"

    def post(self, url: str, field: str = "file", **text: str) -> tuple[int, dict]:
        body, kind = multipart(field, "talk.wav", stand_ins.wav_bytes(0.1), **text)
        request = urllib.request.Request(url, data=body, headers={"Content-Type": kind},
                                         method="POST")
        try:
            with urllib.request.urlopen(request, timeout=5) as answer:
                return answer.status, json.load(answer)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def test_whisper_is_told_the_forms_language(self):
        asked = []

        def transcribe(path, **options):
            asked.append(options.get("language"))
            return {"text": "salut"}
        with stand_ins.installed(mlx_whisper=stand_ins.package("mlx_whisper", transcribe=transcribe)):
            url = self.serve(server.MlxWhisperBackend("whisper"))
            self.assertEqual(self.post(url, language="ro"), (200, {"text": "salut"}))
        self.assertEqual(asked, ["ro"])

    def test_diarization_lists_each_speaker_once_in_order(self):
        folder = checkpoint_folder(self, "sortformer")
        with mock.patch.dict(sys.modules, nemo_modules()):
            backend = server.SortformerBackend(str(folder), "bf16")
            backend.model.turns = ["1.0 2.0 1", "0.0 1.0 0", "2.0 3.0 1"]
            status, answer = self.post(self.serve(backend))
        self.assertEqual((status, answer["speakers"]), (200, ["speaker_0", "speaker_1"]))
        self.assertEqual(len(answer["segments"]), 3)

    def test_voice_detection_takes_the_forms_threshold_or_its_own(self):
        root = temporary.folder(self)
        (root / "src" / "silero_vad").mkdir(parents=True)
        asked: list = []

        def get_speech_timestamps(audio, model, **options):
            asked.append((options["threshold"], options["min_silence_duration_ms"]))
            return []
        modules = {"silero_vad": stand_ins.package(
                       "silero_vad", get_speech_timestamps=get_speech_timestamps,
                       load_silero_vad=lambda onnx: "onnx"),
                   "soundfile": stand_ins.package("soundfile",
                                                  read=lambda path, dtype: ([0.0], 16000)),
                   "torch": torch(), "numpy": stand_ins.package("numpy")}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "path", list(sys.path)):
            url = self.serve(server.SileroBackend(str(root / "src" / "silero_vad")))
            self.assertEqual(self.post(url, threshold="0.7"), (200, {"segments": []}))
            self.post(url)
        self.assertEqual(asked, [(0.7, 100), (0.5, 100)])

    def test_an_upload_with_no_recording_is_refused_by_name(self):
        with stand_ins.installed(mlx_whisper=stand_ins.package("mlx_whisper")):
            url = self.serve(server.MlxWhisperBackend("whisper"))
        status, answer = self.post(url, field="notes")
        self.assertEqual(status, 400)
        self.assertIn("must contain an audio file", json.dumps(answer))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy belongs to the isolated VAD runtime")
class ResamplingTests(unittest.TestCase):
    """Silero is fed mono 16 kHz, whatever the upload was."""

    def test_a_stereo_24_khz_recording_reaches_silero_as_mono_16_khz(self):
        import numpy as np

        stereo = np.column_stack((np.ones(24000, dtype="float32"), np.zeros(24000, dtype="float32")))
        root = temporary.folder(self)
        (root / "src" / "silero_vad").mkdir(parents=True)
        fed: list = []
        modules = {"silero_vad": stand_ins.package(
                       "silero_vad", get_speech_timestamps=lambda audio, model, **_: fed.append(audio),
                       load_silero_vad=lambda onnx: "onnx"),
                   "soundfile": stand_ins.package("soundfile", read=lambda path, dtype: (stereo, 24000)),
                   "torch": types.SimpleNamespace(from_numpy=lambda samples: samples)}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "path", list(sys.path)):
            server.SileroBackend(str(root / "src" / "silero_vad")).segments("talk.wav")
        self.assertEqual(len(fed[0]), 16000)
        self.assertAlmostEqual(float(fed[0].mean()), 0.5)

    def test_an_empty_recording_is_refused(self):
        import numpy as np

        root = temporary.folder(self)
        (root / "src" / "silero_vad").mkdir(parents=True)
        modules = {"silero_vad": stand_ins.package("silero_vad", get_speech_timestamps=None,
                                                   load_silero_vad=lambda onnx: "onnx"),
                   "soundfile": stand_ins.package(
                       "soundfile", read=lambda path, dtype: (np.array([], dtype="float32"), 16000)),
                   "torch": types.SimpleNamespace(from_numpy=lambda samples: samples)}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "path", list(sys.path)), \
                self.assertRaisesRegex(ValueError, "empty"):
            server.SileroBackend(str(root / "src" / "silero_vad")).segments("talk.wav")


if __name__ == "__main__":
    unittest.main()
