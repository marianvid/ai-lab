"""NeuTTS (Neuphonic) with a local fine-tuned backbone: cloning only."""
from __future__ import annotations

from ...types import ModelSet
from ._plain import PlainSpeechEngine


class NeuTtsEngine(PlainSpeechEngine):
    """A NeuTTS backbone folder; its eSpeak language comes from configuration."""

    id = "neutts"
    display_name = "NeuTTS"
    backend = "neutts"
    seed_supported = True
    reference_supported = True
    reference_required = True
    option_flags = ("language",)
    # The same ranges as `ai_lab.speech.plain.neutts_backend.KNOBS` (a test holds them equal).
    knobs = {"temperature": (float, 0.05, 2.0), "top_k": (int, 1, 1000)}

    def plan(self, model: ModelSet, port: int, params: dict):
        """Refused without a language: the phonemizer needs an eSpeak code."""
        if not self._options(model, params).get("language"):
            raise ValueError(f"NeuTTS needs a language (an eSpeak code) for {model.name}")
        return super().plan(model, port, params)
