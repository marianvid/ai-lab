"""OmniVoice (k2-fsa): cloning, voice design from an instruction, or its own voice."""
from __future__ import annotations

from ._plain import PlainSpeechEngine


class OmniVoiceEngine(PlainSpeechEngine):
    """OmniVoice on the Mac's GPU."""

    id = "omnivoice"
    display_name = "OmniVoice"
    backend = "omnivoice"
    seed_supported = True
    reference_supported = True
    instruction_visible = True
    option_flags = ("default_language",)
    # The same ranges as `ai_lab.speech.plain.omnivoice_backend.KNOBS` (a test holds them equal).
    knobs = {"num_step": (int, 1, 64), "guidance_scale": (float, 0.0, 10.0),
             "speed": (float, 0.5, 2.0)}
