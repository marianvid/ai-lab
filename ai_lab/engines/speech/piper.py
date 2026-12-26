"""Piper voices (ONNX, CPU); the default voice comes from configuration."""
from __future__ import annotations

from ...types import ModelSet
from ._plain import PlainSpeechEngine


class PiperEngine(PlainSpeechEngine):
    """A folder of Piper voices, one chosen by `speaker`."""

    id = "piper"
    display_name = "Piper"
    backend = "piper"
    speaker_visible = True
    option_flags = ("default_voice",)
    # The same ranges as `ai_lab.speech.plain.piper_backend.KNOBS` (a test holds them equal).
    knobs = {"length_scale": (float, 0.5, 2.0), "noise_scale": (float, 0.0, 1.5),
             "noise_w_scale": (float, 0.0, 1.5)}

    def plan(self, model: ModelSet, port: int, params: dict):
        """Refused without a default voice: a request without `speaker` needs one."""
        if not self._options(model, params).get("default_voice"):
            raise ValueError(f"Piper needs a default_voice for {model.name}")
        return super().plan(model, port, params)
