"""dots.tts (dots-studio) behind the shared speech contract.

It clones a voice from a reference clip and its transcript. Its runtime is
written for Nvidia cards: it refuses to start without CUDA and puts the model
on the CPU. Here the refusal is skipped and the model moved to the Mac's GPU
(MPS) by hand, in full precision: half precision (bfloat16) stops Metal with
a failed assertion (measured 2026-12-26). It is slow on a Mac: about ten
seconds of work per second of speech.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

from ..contract import (ReferenceFile, knob_request, language_choice, samples_of,
                       validate_payload, wav_result)

KNOBS = {"num_steps": (int, 1, 64), "guidance_scale": (float, 0.0, 10.0),
         "speaker_scale": (float, 0.0, 5.0)}
DEFAULTS = {"num_steps": 10, "guidance_scale": 1.2, "speaker_scale": 1.5}
LANGUAGES = {"romanian": "ro", "ro": "ro", "english": "en", "en": "en"}


class DotsBackend:
    """One dots.tts model, one line at a time."""

    def __init__(self, model_path: Path, default_language: str) -> None:
        import torch
        from dots_tts.runtime import DotsTtsRuntime

        if not (model_path / "config.json").is_file():
            raise ValueError("dots.tts checkpoint folder is absent")
        if not torch.cuda.is_available():
            # Its CUDA-only check, skipped: the model is moved to the GPU below.
            # Written against dots-tts 0.3.1; a version without this method
            # stops here rather than running unchecked.
            if not hasattr(DotsTtsRuntime, "_check_torch_env"):
                raise RuntimeError("dots-tts no longer has _check_torch_env; this backend "
                                   "was written against 0.3.1: read the new version first")
            DotsTtsRuntime._check_torch_env = lambda _self, _precision: None
        runtime = DotsTtsRuntime.from_pretrained(str(model_path), precision="float32")
        if not torch.cuda.is_available() and torch.backends.mps.is_available():
            runtime.device = torch.device("mps")
            runtime.model = runtime.model.to(runtime.device)
        self.runtime = runtime
        self.default_language = language_choice(default_language, LANGUAGES, None)
        self.model_name = model_path.name
        self.lock = Lock()

    def generate(self, body: dict) -> dict:
        """One line in the cloned voice, as base64 WAV."""
        from dots_tts.utils.util import seed_everything

        body, asked = knob_request(body, KNOBS)
        request = validate_payload(body, seed=True, reference=True)
        if body.get("model") not in (None, self.model_name):
            raise ValueError(f"this engine serves {self.model_name}")
        if request["speaker"] or request["instruction"]:
            raise ValueError("dots.tts takes neither a named voice nor an instruction; "
                             "clone one with reference audio")
        if request["reference_audio"] is None:
            raise ValueError("dots.tts needs reference_audio and reference_text to clone from")
        language = language_choice(request["language"], LANGUAGES, self.default_language)
        used = {**DEFAULTS, **asked}
        with self.lock, ReferenceFile(request["reference_audio"]) as reference:
            if request["seed"] is not None:
                seed_everything(request["seed"])
            out = self.runtime.generate(text=request["text"], prompt_audio_path=reference,
                                        prompt_text=request["reference_text"] or None,
                                        language=language, **used)
        result = wav_result(self.model_name, "dots", samples_of(out["audio"]),
                            int(out["sample_rate"]))
        result["seed"] = request["seed"]
        result["settings"] = used
        return result
