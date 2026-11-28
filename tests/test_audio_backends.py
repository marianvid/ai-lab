"""The speech-to-text, diarization and voice-detection engines, built by their real constructors.

NeMo, mlx-whisper, pyannote.audio, Silero and torch exist only in the engines'
own environments, with weights. Stand-ins take their place here (as in
`support/stand_ins.py`), so each backend's constructor, its call into the
library and its answer run as in service, and one runs behind the real HTTP
host. What cannot be tested this way is the model: what the weights hear.
"""

from __future__ import annotations

import json
import sys
import threading
import types
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

from ai_lab.audio import server
from tests.support import stand_ins, temporary


def torch() -> Any:
    """torch with a card, its precisions, and `from_numpy` passing samples through."""
    module: Any = stand_ins.torch(cuda=True)
    module.float16 = "float16"
    module.from_numpy = lambda samples: ("tensor", list(samples))
    return module


class NemoModel:
    """A restored NeMo model: records where it was put and what it was asked."""

    restored: list[str] = []

    def __init__(self):
        self.placed: dict = {}
        self.transcribed: list[tuple[list, dict]] = []
        self.diarized: list[tuple[list, dict]] = []
        self.answer: Any = "bună ziua"
        self.turns: list = []

    @classmethod
    def restore_from(cls, checkpoint):
        cls.restored.append(checkpoint)
        return cls()

    def to(self, device, dtype):
        self.placed = {"device": device, "dtype": dtype}
        return self

    def eval(self):
        return self

    def transcribe(self, paths, source_lang=None, target_lang=None, task=None, pnc=None):
        self.transcribed.append((paths, {"source_lang": source_lang, "target_lang": target_lang,
                                         "task": task, "pnc": pnc}))
        return [types.SimpleNamespace(text=self.answer)]

    def diarize(self, paths, **options):
        self.diarized.append((paths, options))
        return [self.turns]


def nemo_modules(model_class=NemoModel) -> dict:
    asr = stand_ins.package("nemo.collections.asr",
                            models=types.SimpleNamespace(ASRModel=model_class))
    return {"nemo": stand_ins.package("nemo"), "nemo.collections": stand_ins.package(
        "nemo.collections", asr=asr), "nemo.collections.asr": asr, "torch": torch()}


def checkpoint_folder(test, name: str) -> Path:
    folder = temporary.folder(test) / name
    folder.mkdir()
    (folder / f"{name}.nemo").write_bytes(b"")
    return folder


class NemoTests(unittest.TestCase):
    def test_canary_is_restored_on_the_card_and_told_romanian_unless_asked(self):
        folder = checkpoint_folder(self, "canary-1b-v2")
        with mock.patch.dict(sys.modules, nemo_modules()):
            backend = server.NemoBackend(str(folder), "bf16")
            self.assertEqual(backend.model_kind, "canary")
            self.assertEqual(backend.model.placed, {"device": "cuda", "dtype": "bfloat16"})
            self.assertEqual(backend.transcribe("talk.wav"), "bună ziua")
            backend.transcribe("talk.wav", "en")
        self.assertEqual(NemoModel.restored[-1], str(folder / "canary-1b-v2.nemo"))
        self.assertEqual([options for _, options in backend.model.transcribed], [
            {"source_lang": "ro", "target_lang": "ro", "task": "asr", "pnc": "yes"},
            {"source_lang": "en", "target_lang": "en", "task": "asr", "pnc": "yes"}])

    def test_a_model_answering_plain_text_and_an_empty_one_both_give_text(self):
        folder = checkpoint_folder(self, "parakeet-tdt")
        with mock.patch.dict(sys.modules, nemo_modules()):
            backend = server.NemoBackend(str(folder), "fp16")
            self.assertEqual(backend.model_kind, "parakeet")
            backend.model.answer = None
            self.assertEqual(backend.transcribe("talk.wav"), "")
        self.assertEqual(backend.model.placed["dtype"], "float16")

    def test_sortformer_names_its_speakers_and_refuses_a_broken_segment(self):
        folder = checkpoint_folder(self, "sortformer")
        with mock.patch.dict(sys.modules, nemo_modules()):
            backend = server.SortformerBackend(str(folder), "fp32")
            backend.model.turns = ["0.0 1.5 0", ("1.5", "3.25", "host")]
            self.assertEqual(backend.diarize("talk.wav"), [
                {"start": 0.0, "end": 1.5, "speaker": "speaker_0"},
                {"start": 1.5, "end": 3.25, "speaker": "host"}])
            self.assertEqual(backend.model.diarized[0][1], {"batch_size": 1, "verbose": False})
            backend.model.turns = ["0.0 1.5"]
            with self.assertRaisesRegex(ValueError, "unexpected diarization segment"):
                backend.diarize("talk.wav")


class WhisperTests(unittest.TestCase):
    def test_mlx_whisper_names_the_language_only_when_asked(self):
        asked = []

        def transcribe(path, **options):
            asked.append((path, options))
            return {"text": "hello"}
        with stand_ins.installed(mlx_whisper=stand_ins.package("mlx_whisper", transcribe=transcribe)):
            backend = server.MlxWhisperBackend("mlx-community/whisper-large-v3")
            self.assertEqual(backend.transcribe("a.wav"), "hello")
            backend.transcribe("a.wav", "ro")
        self.assertEqual(asked, [
            ("a.wav", {"path_or_hf_repo": "mlx-community/whisper-large-v3"}),
            ("a.wav", {"path_or_hf_repo": "mlx-community/whisper-large-v3", "language": "ro"})])


class Turn:
    def __init__(self, start, end):
        self.start, self.end = start, end


class Diarization:
    def __init__(self, tracks):
        self.tracks = tracks

    def itertracks(self, yield_label):
        assert yield_label
        return iter(self.tracks)


class PyannotePipeline:
    made: list[PyannotePipeline] = []

    def __init__(self, root):
        self.root, self.device = root, types.SimpleNamespace(type="")
        PyannotePipeline.made.append(self)

    @classmethod
    def from_pretrained(cls, root):
        return cls(root)

    def to(self, device):
        self.device = device

    def __call__(self, path):
        # pyannote 4 wraps the annotation; the backend reads either shape.
        return types.SimpleNamespace(speaker_diarization=Diarization(
            [(Turn(0, 2.5), "track", "SPEAKER_01"), (Turn(2.5, 4), "track", "SPEAKER_00")]))


class PyannoteTests(unittest.TestCase):
    def test_the_pipeline_goes_to_the_card_and_its_turns_come_back_in_seconds(self):
        audio = stand_ins.package("pyannote.audio", Pipeline=PyannotePipeline)
        modules = {"torch": torch(), "pyannote": stand_ins.package("pyannote", audio=audio),
                   "pyannote.audio": audio}
        with mock.patch.dict(sys.modules, modules):
            backend = server.PyannoteBackend("/models/pyannote/3.1", "bf16")
            turns = backend.diarize("talk.wav")
        self.assertEqual(PyannotePipeline.made[-1].root, "/models/pyannote/3.1")
        self.assertEqual(PyannotePipeline.made[-1].device.type, "cuda")
        self.assertEqual(turns, [{"start": 0.0, "end": 2.5, "speaker": "SPEAKER_01"},
                                 {"start": 2.5, "end": 4.0, "speaker": "SPEAKER_00"}])


class SileroTests(unittest.TestCase):
    def silero(self, asked: list) -> dict:
        def get_speech_timestamps(audio, model, **options):
            asked.append((audio, model, options))
            return [{"start": 0.5, "end": 1.0}]
        return {
            "silero_vad": stand_ins.package("silero_vad", get_speech_timestamps=get_speech_timestamps,
                                            load_silero_vad=lambda onnx: ("onnx" if onnx else "jit")),
            "soundfile": stand_ins.package("soundfile",
                                           read=lambda path, dtype: ([0.0, 0.1, 0.2], 16000)),
            "torch": torch(), "numpy": stand_ins.package("numpy")}

    def test_it_finds_its_source_tree_above_the_weights_and_runs_the_onnx_model(self):
        root = temporary.folder(self)
        (root / "src" / "silero_vad").mkdir(parents=True)
        weights = root / "src" / "silero_vad" / "data"
        weights.mkdir()
        asked: list = []
        with mock.patch.dict(sys.modules, self.silero(asked)), \
                mock.patch.object(sys, "path", list(sys.path)):
            backend = server.SileroBackend(str(weights))
            self.assertIn(str(root.resolve() / "src"), sys.path)
            self.assertEqual(backend.segments("talk.wav", 0.6, 250), [{"start": 0.5, "end": 1.0}])
        audio, model, options = asked[0]
        self.assertEqual((audio, model), (("tensor", [0.0, 0.1, 0.2]), "onnx"))
        self.assertEqual(options, {"sampling_rate": 16000, "threshold": 0.6,
                                   "min_silence_duration_ms": 250, "return_seconds": True})

    def test_weights_with_no_source_tree_above_them_are_refused(self):
        with mock.patch.dict(sys.modules, self.silero([])), \
                self.assertRaisesRegex(RuntimeError, "Silero source tree not found"):
            server.SileroBackend(str(temporary.folder(self)))


def multipart(field: str, filename: str, data: bytes, **text: str) -> tuple[bytes, str]:
    boundary = "ai-lab-test-boundary"
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
             .encode() for name, value in text.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
                 f'filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + data + b"\r\n")
    return b"".join(parts) + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


class OverHttpTests(unittest.TestCase):
    """An upload reaches a real backend through the host the engine process serves."""

    def test_a_recording_posted_to_the_transcription_path_comes_back_as_text(self):
        folder = checkpoint_folder(self, "canary-1b-v2")
        with mock.patch.dict(sys.modules, nemo_modules()):
            backend = server.NemoBackend(str(folder), "bf16")
            handler = type("Bound", (server.AudioHost,), {"backend": backend, "model_name": "canary"})
            host = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=host.serve_forever, daemon=True).start()
            self.addCleanup(host.server_close)
            self.addCleanup(host.shutdown)
            body, kind = multipart("file", "talk.flac", stand_ins.wav_bytes(0.1), language="en")
            request = urllib.request.Request(
                f"http://127.0.0.1:{host.server_port}{server.NemoBackend.path}", data=body,
                headers={"Content-Type": kind}, method="POST")
            with urllib.request.urlopen(request, timeout=5) as answer:
                self.assertEqual(json.load(answer), {"text": "bună ziua"})
        paths, options = backend.model.transcribed[0]
        self.assertTrue(paths[0].endswith(".flac"), "the recording lost its kind")
        self.assertFalse(Path(paths[0]).exists(), "the recording was left on disk")
        self.assertEqual(options["source_lang"], "en")


class MainTests(unittest.TestCase):
    def test_the_named_backend_is_built_and_served_under_its_name(self):
        built = []

        class Recorder:
            def __init__(self, model, precision):
                built.append((model, precision))
        argv = ["audio", "--backend", "nemo", "--model", "/models/canary", "--name", "canary",
                "--port", "9200", "--precision", "fp16"]
        with mock.patch.dict(server.BACKENDS, {"nemo": Recorder}), \
                mock.patch.object(server, "serve_uploads") as serve, \
                mock.patch.object(sys, "argv", argv):
            server.main()
        self.assertEqual(built, [("/models/canary", "fp16")])
        host, backend, name, address = serve.call_args.args
        self.assertEqual((host, type(backend), name, address),
                         (server.AudioHost, Recorder, "canary", ("127.0.0.1", 9200)))


if __name__ == "__main__":
    unittest.main()
