"""OmniVoice (k2-fsa) behind the shared speech contract.

It clones a voice from a reference clip and its transcript, designs one from
an `instruction` when there is no clip, or picks a voice of its own when there
is neither. On a Mac it runs on the GPU (MPS) in half precision.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

from ..contract import (ReferenceFile, apply_seed, knob_request, language_choice,
                       samples_of, validate_payload, wav_result)

SAMPLE_RATE = 24000
KNOBS = {"num_step": (int, 1, 64), "guidance_scale": (float, 0.0, 10.0),
         "speed": (float, 0.5, 2.0)}
# The names a request may give its language, and OmniVoice's own code for each.
LANGUAGES = {"romanian": "ro", "ro": "ro", "english": "en", "en": "en"}


class OmniVoiceBackend:
    """One OmniVoice model, one line at a time."""

    def __init__(self, model_path: Path, default_language: str) -> None:
        import torch
        from omnivoice import OmniVoice

        if not (model_path / "config.json").is_file():
            raise ValueError("OmniVoice checkpoint folder is absent")
        self.device = ("cuda:0" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.model = OmniVoice.from_pretrained(str(model_path), device_map=self.device,
                                               dtype=dtype)
        self.default_language = language_choice(default_language, LANGUAGES, None)
        self.model_name = model_path.name
        self.lock = Lock()

    def generate(self, body: dict) -> dict:
        """One line, cloned, designed or in a voice of its own, as base64 WAV."""
        body, asked = knob_request(body, KNOBS)
        request = validate_payload(body, seed=True, reference=True)
        if body.get("model") not in (None, self.model_name):
            raise ValueError(f"this engine serves {self.model_name}")
        if request["speaker"]:
            raise ValueError("OmniVoice has no named voices; clone one with reference audio")
        language = language_choice(request["language"], LANGUAGES, self.default_language)
        with self.lock, ReferenceFile(request["reference_audio"]) as reference:
            clone = {}
            if reference:
                clone = {"ref_audio": reference, "ref_text": request["reference_text"] or None}
            if request["instruction"]:
                clone["instruct"] = request["instruction"]
            apply_seed(request["seed"])
            audio = self.model.generate(text=request["text"], language=language, **asked, **clone)
        result = wav_result(self.model_name, "omnivoice", samples_of(audio), SAMPLE_RATE)
        result["seed"] = request["seed"]
        result["settings"] = asked
        return result
