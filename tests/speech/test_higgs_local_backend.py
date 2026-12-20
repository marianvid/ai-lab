"""Higgs TTS 3 in-process (`speech/higgs_local_backend.py`), built by its real constructor.

transformers and the Higgs port exist only in the engine's own environment,
with weights. A stand-in transformers hands the constructor a tiny model whose
class lives in a stand-in port module, as the real remote code does. Two kinds
of test:
- without torch (the ai-lab environment): a stand-in torch; the constructor,
  the request checks, the remembered reference voices and the end-of-audio
  state machine;
- with a real torch (any environment that has one): the same tiny model,
  made of real tensors, generating a group of lines frame by frame, so the
  group's padding, its cache selection, its per-line limits and seeds run as
  in service.
What cannot be tested either way is the model: what the weights say.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import sys
import threading
import types
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest import mock

from ai_lab.speech import higgs_local_backend as higgs
from tests.support import stand_ins, temporary

HAS_TORCH = importlib.util.find_spec("torch") is not None
PORT_MODULE = "ai_lab_test_higgs_port"
CODEBOOKS, VOCABULARY, WIDTH = 2, 8, 4
BOC_ID, EOC_ID = 6, 7


class SamplerState:
    """The port's per-line state: the delay pattern's progress and the end of audio."""

    def __init__(self, num_codebooks):
        self.num_codebooks = num_codebooks
        self.delay_count = 0
        self.eoc_countdown = None
        self.generation_done = False


def port() -> types.ModuleType:
    return stand_ins.package(PORT_MODULE, BOC_ID=BOC_ID, EOC_ID=EOC_ID, _SamplerState=SamplerState,
                             apply_delay_pattern=lambda codes: codes,
                             reverse_delay_pattern=lambda codes: codes)


class Cache:
    """The model's cache: which rows it was told to keep."""

    def __init__(self):
        self.kept: list[list[int]] = []

    def batch_select_indices(self, index):
        self.kept.append([int(value) for value in index])


class TinyModel:
    """The port's model, as small as it can be: what the backend reaches into, and nothing else.

    With a real torch its hidden state is the embedding it is fed, its audio
    head gives every ordinary code the same odds (so a line's seed alone picks
    its codes) and never the special ones, unless `ends_after` frames: then it
    asks for the end of audio. Decoding turns codes into their own values, so
    the samples show which codes were drawn.
    """

    num_codebooks = CODEBOOKS

    def __init__(self, torch: Any = None):
        self.torch = torch
        self.config = types.SimpleNamespace()
        self.device = None
        self.codec_loaded = False
        self.cache = Cache()
        self.heads = 0
        self.ends_after: int | None = None
        self.encoded: list = []
        self.prompts: list[dict] = []

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def get_audio_codec(self):
        self.codec_loaded = True

    def _encode_reference(self, samples, rate):
        self.encoded.append(rate)
        return self.torch.ones(3, CODEBOOKS, dtype=self.torch.long)

    def _build_prompt_ids(self, tokenizer, text, num_ref_tokens, reference_text):
        self.prompts.append({"text": text, "num_ref_tokens": num_ref_tokens,
                             "reference_text": reference_text})
        if text.startswith("broken"):
            raise ValueError("the port could not read this prompt")
        return list(range(len(text)))

    def _prefill_embeds(self, ids, delayed):
        return (self.torch.full((len(ids), WIDTH), 0.5),)

    def model(self, inputs_embeds, past_key_values=None, **_options):
        return types.SimpleNamespace(past_key_values=past_key_values or self.cache,
                                     last_hidden_state=inputs_embeds)

    def audio_head(self, hidden):
        torch = self.torch
        self.heads += 1
        logits = torch.zeros(hidden.shape[0], CODEBOOKS, VOCABULARY)
        logits[..., BOC_ID] = logits[..., EOC_ID] = -1e9
        if self.ends_after is not None and self.heads > self.ends_after:
            logits[:, 0, EOC_ID] = 1e9
        return logits

    def audio_embedding(self, codes):
        return codes.float().mean(-1, keepdim=True).expand(-1, WIDTH).contiguous()

    def _decode_codes(self, codes):
        return codes[:, 0].float()


TinyModel.__module__ = PORT_MODULE


def transformers(model: TinyModel) -> types.ModuleType:
    made = types.SimpleNamespace(tokenizer=[], model=[])

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path):
            made.tokenizer.append(path)
            return "tokenizer"

    class AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(path, **options):
            made.model.append((path, options))
            return model
    module = stand_ins.package("transformers", AutoTokenizer=AutoTokenizer,
                               AutoModelForCausalLM=AutoModelForCausalLM)
    module.made = made  # type: ignore[attr-defined]
    return module


def checkpoint(test: unittest.TestCase, codec: bool = True) -> Path:
    folder = temporary.folder(test) / "higgs-tts-3-4b"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    if codec:
        (folder / "codec").mkdir()
    return folder


def reference_clip() -> str:
    return base64.b64encode(stand_ins.wav_bytes(0.1)).decode()


class Built(unittest.TestCase):
    """A backend built by its constructor on the tiny model; `torch` is real or a stand-in."""

    torch_module: Any = None

    def build(self, model: TinyModel | None = None, folder: Path | None = None,
              port_module: types.ModuleType | None = None, **options) -> higgs.HiggsLocalBackend:
        self.model = model or TinyModel(self.torch_module)
        self.transformers = transformers(self.model)
        modules = {"transformers": self.transformers, PORT_MODULE: port_module or port(),
                   "soundfile": self.soundfile()}
        if not HAS_TORCH or self.torch_module is None or "torch" in options:
            modules["torch"] = options.pop("torch", None) or stand_ins.torch()
        patch = mock.patch.dict(sys.modules, modules)
        patch.start()
        self.addCleanup(patch.stop)
        return higgs.HiggsLocalBackend(folder or checkpoint(self), **options)

    def soundfile(self) -> types.ModuleType:
        module: Any = stand_ins.soundfile()

        def read(source, dtype, always_2d):
            data = source.read()
            if not data.startswith(b"RIFF"):
                raise RuntimeError("Error opening the reference: unknown format")
            if self.torch_module is None:
                return [[0.0]], 8000
            import numpy
            return numpy.zeros((800, 1), dtype="float32"), 8000
        module.read = read
        return module


class ConstructorTests(Built):
    def test_the_checkpoint_is_loaded_with_its_local_codec_and_the_port_is_checked(self):
        folder = checkpoint(self)
        backend = self.build(folder=folder)
        path, options = self.transformers.made.model[0]
        self.assertEqual((path, options["trust_remote_code"]), (str(folder), True))
        self.assertEqual(self.model.config.audio_tokenizer_id, str(folder / "codec"))
        self.assertTrue(self.model.codec_loaded, "the codec would load on the first request")
        self.assertEqual((backend.device, backend.model_name), ("cpu", "higgs-tts-3-4b"))
        self.assertIs(backend.port, sys.modules[PORT_MODULE])

    def test_the_card_is_used_when_there_is_one(self):
        self.assertEqual(self.build(torch=stand_ins.torch(cuda=True)).device, "cuda")

    def test_a_checkpoint_without_its_codec_is_refused(self):
        with self.assertRaisesRegex(ValueError, "codec/ directory is absent"):
            self.build(folder=checkpoint(self, codec=False))

    def test_a_port_that_renamed_a_helper_stops_the_load(self):
        renamed = port()
        del renamed.reverse_delay_pattern
        with self.assertRaisesRegex(RuntimeError, "port.reverse_delay_pattern"):
            self.build(port_module=renamed)


class RequestTests(Built):
    def test_what_higgs_cannot_honour_is_refused_before_it_queues(self):
        backend = self.build()
        cases = {"another model": {"text": "hi", "model": "qwen-tts"},
                 "an instruction": {"text": "hi", "instruction": "whisper"},
                 "a named voice": {"text": "hi", "speaker": "Vivian"}}
        for case, body in cases.items():
            with self.subTest(case), self.assertRaises(ValueError):
                backend.generate(body)
        self.assertEqual(self.model.prompts, [], "a refused request reached the model")

    def test_sampling_knobs_out_of_range_or_not_numbers_are_refused_before_they_queue(self):
        backend = self.build()
        cases: dict[str, dict] = {"temperature 0": {"temperature": 0}, "top_p above 1": {"top_p": 1.5},
                 "top_k a fraction": {"top_k": 2.5}, "max_new_tokens 0": {"max_new_tokens": 0},
                 "a word": {"temperature": "hot"}, "a boolean": {"top_k": True}}
        for case, knobs in cases.items():
            with self.subTest(case), self.assertRaises(ValueError):
                backend.generate({"text": "hi", **knobs})
        self.assertEqual(self.model.prompts, [], "a refused request reached the model")

    def test_knobs_in_the_request_reach_the_line_and_the_answer_says_those_used(self):
        backend = self.build()
        with mock.patch.object(backend.queue, "submit", return_value=None) as submit, \
                mock.patch.object(higgs, "wav_result", return_value={"data": []}):
            answer = backend.generate({"text": "hi", "seed": 4, "temperature": 0.8,
                                       "top_k": 40, "top_p": None, "max_new_tokens": 9999})
        sampling = submit.call_args.args[0]["sampling"]
        self.assertEqual((sampling["temperature"], sampling["top_p"], sampling["top_k"],
                          sampling["max_frames"]), (0.8, 0.95, 40, higgs.MAX_FRAMES))
        self.assertEqual(answer["sampling"], {
            "temperature": 0.8, "top_p": 0.95, "top_k": 40,
            "max_new_tokens": higgs.frame_limit("hi")})
        self.assertEqual(answer["seed"], 4)

    def test_a_request_without_knobs_gets_the_defaults(self):
        backend = self.build()
        with mock.patch.object(backend.queue, "submit", return_value=None), \
                mock.patch.object(higgs, "wav_result", return_value={"data": []}):
            answer = backend.generate({"text": "hi"})
        self.assertEqual(answer["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 50,
                                              "max_new_tokens": higgs.frame_limit("hi")})

    def test_knobs_from_both_the_page_and_the_request_are_refused(self):
        backend = self.build()
        with self.assertRaisesRegex(ValueError, "either in the request or from the page"):
            backend.generate({"text": "hi", "temperature": 0.5}, higgs.sampling_settings())

    def test_a_reference_that_cannot_be_read_fails_its_own_line(self):
        backend = self.build()
        with mock.patch.object(sys.modules["soundfile"], "read", side_effect=RuntimeError("bad clip")), \
                self.assertRaisesRegex(RuntimeError, "bad clip"):
            backend.generate({"text": "hello", "reference_audio": reference_clip()})
        self.assertEqual(self.model.prompts, [])


def frames_of(answer: dict) -> int:
    """How many audio frames an answer holds: the tiny model decodes one sample per frame."""
    with wave.open(io.BytesIO(base64.b64decode(answer["data"][0]["b64_wav"]))) as audio:
        return audio.getnframes()


@unittest.skipUnless(HAS_TORCH, "torch is not installed here (it is in the engine's environment)")
class GroupTests(Built):
    """The tiny model in real tensors: lines that arrive together, generated as one group."""

    def setUp(self):
        import torch
        self.torch_module = torch
        patch = mock.patch.object(torch.backends.mps, "is_available", return_value=False)
        patch.start()
        self.addCleanup(patch.stop)

    def speak(self, backend, *lines: dict) -> list:
        """Every line submitted at the same moment; each answer, or the error it raised."""
        answers: list = [None] * len(lines)
        start = threading.Barrier(len(lines))

        def one(index, line):
            body = {"text": line["text"], "seed": line["seed"]}
            if line.get("reference"):
                body["reference_audio"] = line["reference"]
            sampling = {**higgs.sampling_settings(), "max_frames": line["frames"]}
            start.wait()
            try:
                answers[index] = backend.generate(body, sampling)
            except Exception as error:      # noqa: BLE001 - the answer under test
                answers[index] = error
        threads = [threading.Thread(target=one, args=item) for item in enumerate(lines)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        return answers

    def grouped(self, model: TinyModel | None = None, size: int = 2) -> higgs.HiggsLocalBackend:
        return self.build(model=model, max_batch=size, window_ms=300)

    def test_lines_end_at_their_own_limit_and_leave_the_cache(self):
        backend = self.grouped()
        answers = self.speak(backend, {"text": "a short line", "seed": 1, "frames": 3},
                             {"text": "a longer line here", "seed": 2, "frames": 5})
        self.assertEqual([frames_of(answer) for answer in answers], [3, 5])
        self.assertEqual([len(kept) for kept in self.model.cache.kept], [1],
                         "the finished line stayed in the cache")

    def test_a_line_draws_the_same_codes_whoever_shares_its_group(self):
        line = {"text": "the same words", "seed": 7, "frames": 6}
        alone = self.speak(self.grouped(size=1), line)[0]
        grouped = self.speak(self.grouped(), {"text": "another line entirely", "seed": 3,
                                              "frames": 4}, line)[1]
        self.assertEqual(alone["data"], grouped["data"])
        self.assertEqual((alone["seed"], grouped["seed"]), (7, 7))

    def test_the_end_of_audio_ends_a_line_before_its_limit(self):
        model = TinyModel(self.torch_module)
        model.ends_after = 3
        answer = self.speak(self.grouped(model, size=1), {"text": "ends early", "seed": 5,
                                                          "frames": 50})[0]
        # Three frames before the end code; the end code itself and after are not audio.
        self.assertEqual(frames_of(answer), 3, "frames after the end code were kept")

    def test_a_line_that_never_got_going_is_silent(self):
        answer = self.speak(self.grouped(size=1), {"text": "one", "seed": 1, "frames": 1})[0]
        self.assertEqual(frames_of(answer), 0)

    def test_a_broken_prompt_fails_its_line_and_the_others_are_spoken(self):
        answers = self.speak(self.grouped(), {"text": "broken prompt", "seed": 1, "frames": 3},
                             {"text": "good line", "seed": 2, "frames": 3})
        self.assertIsInstance(answers[0], ValueError)
        self.assertEqual(frames_of(answers[1]), 3)

    def test_a_reference_voice_is_encoded_once_and_counted_in_the_prompt(self):
        backend = self.grouped(size=1)
        clip = reference_clip()
        for text in ("first", "second"):
            self.speak(backend, {"text": text, "seed": 1, "frames": 3, "reference": clip})
        self.assertEqual(self.model.encoded, [8000], "the same voice was encoded twice")
        self.assertEqual([prompt["num_ref_tokens"] for prompt in self.model.prompts], [3, 3])

    def test_only_the_newest_reference_voices_are_remembered(self):
        backend = self.grouped(size=1)
        clips = [base64.b64encode(stand_ins.wav_bytes(0.1 + index / 100)).decode()
                 for index in range(3)]
        with mock.patch.object(higgs, "MAX_REFERENCES", 2):
            for clip in [*clips, clips[0]]:
                self.speak(backend, {"text": "line", "seed": 1, "frames": 3, "reference": clip})
        self.assertEqual(len(self.model.encoded), 4, "the oldest voice was still remembered")


if __name__ == "__main__":
    unittest.main()
