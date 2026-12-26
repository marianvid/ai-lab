"""Piper voices (ONNX, CPU) behind the shared speech contract.

A Piper checkpoint folder holds one or more voices, each an `.onnx` file with
its `.onnx.json` beside it, under `voices/<name>/`. A voice is chosen by
`speaker` (its folder name); without one, the configured default speaks.
Piper has no seed and does not clone. When the folder ships a text front-end
(`ro_text.py`, the Romanian voices' own), the text goes through it first.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from threading import Lock

from ..contract import knob_request, validate_payload, wav_result

# The knobs a request may set: how long, how varied and how uneven the speech is.
KNOBS = {"length_scale": (float, 0.5, 2.0), "noise_scale": (float, 0.0, 1.5),
         "noise_w_scale": (float, 0.0, 1.5)}
# The silence between two sentences, which Piper emits back to back.
SENTENCE_GAP_S = 0.2


class PiperBackend:
    """Every voice of one Piper folder, loaded once."""

    def __init__(self, model_path: Path, default_voice: str) -> None:
        from piper import PiperVoice

        voices = {path.parent.name: path for path in sorted(model_path.glob("voices/*/*.onnx"))}
        if not voices:
            raise ValueError("Piper folder holds no voices/<name>/<voice>.onnx")
        if default_voice not in voices:
            raise ValueError(f"Piper default voice {default_voice!r} is not in the folder")
        self.voices = {name: PiperVoice.load(str(path)) for name, path in voices.items()}
        self.default_voice = default_voice
        self.model_name = model_path.name
        self.prepare = _front_end(model_path)
        self.lock = Lock()

    def generate(self, body: dict) -> dict:
        """One line in the chosen voice, as base64 WAV; the answer names the voice and knobs."""
        import numpy as np
        from piper import SynthesisConfig

        body, asked = knob_request(body, KNOBS)
        request = validate_payload(body)
        if body.get("model") not in (None, self.model_name):
            raise ValueError(f"this engine serves {self.model_name}")
        if request["instruction"]:
            raise ValueError("Piper does not take instructions")
        if request["language"] not in ("Auto", "Romanian", "romanian", "ro"):
            raise ValueError("these Piper voices speak Romanian only")
        name = request["speaker"] or self.default_voice
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name not in self.voices:
            raise ValueError(f"Unknown voice: {name}; this folder has {', '.join(self.voices)}")
        voice = self.voices[name]
        config = voice.config
        used = {"length_scale": asked.get("length_scale", config.length_scale),
                "noise_scale": asked.get("noise_scale", config.noise_scale),
                "noise_w_scale": asked.get("noise_w_scale", config.noise_w_scale)}
        gap = np.zeros(int(SENTENCE_GAP_S * config.sample_rate), dtype=np.float32)
        parts = []
        with self.lock:
            for piece in self.prepare(request["text"]):
                for chunk in voice.synthesize(piece, syn_config=SynthesisConfig(**used)):
                    parts += [chunk.audio_float_array.astype(np.float32), gap]
        if not parts:
            raise RuntimeError("Piper returned no audio")
        result = wav_result(self.model_name, "piper", np.concatenate(parts[:-1]),
                            config.sample_rate)
        result["speaker"] = name
        result["settings"] = used
        return result


def _front_end(model_path: Path):
    """The folder's own text front-end (`ro_text.prepare`), or the text as one piece."""
    if not (model_path / "ro_text.py").is_file():
        return lambda text: [text]
    sys.path.insert(0, str(model_path))
    try:
        from ro_text import prepare
    finally:
        sys.path.remove(str(model_path))
    return prepare
