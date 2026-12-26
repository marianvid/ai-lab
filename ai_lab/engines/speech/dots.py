"""dots.tts (dots-studio): cloning from a reference clip; slow on a Mac."""
from __future__ import annotations

from ._plain import PlainSpeechEngine


class DotsEngine(PlainSpeechEngine):
    """dots.tts moved to the Mac's GPU in full precision."""

    id = "dots"
    display_name = "dots.tts"
    backend = "dots"
    seed_supported = True
    reference_supported = True
    reference_required = True
    option_flags = ("default_language",)
    # The same ranges as `ai_lab.speech.plain.dots_backend.KNOBS` (a test holds them equal).
    knobs = {"num_steps": (int, 1, 64), "guidance_scale": (float, 0.0, 10.0),
             "speaker_scale": (float, 0.0, 5.0)}
