"""FireRedTTS3 Base: cloning from a reference clip and its transcript."""
from __future__ import annotations

from dataclasses import replace

from ...types import ModelSet
from ..base import LaunchPlan
from ._plain import PlainSpeechEngine


class FireRedTts3Engine(PlainSpeechEngine):
    """FireRedTTS3 on the device its patched checkout reads from FIREREDTTS3_DEVICE."""

    id = "fireredtts3"
    display_name = "FireRedTTS3"
    backend = "fireredtts3"
    seed_supported = True
    reference_supported = True
    reference_required = True
    option_flags = ("default_language",)
    # The same ranges as `ai_lab.speech.plain.fireredtts3_backend.KNOBS` (a test holds them equal).
    knobs = {"n_timesteps": (int, 1, 64), "inference_cfg": (float, 0.0, 10.0)}

    def plan(self, model: ModelSet, port: int, params: dict) -> LaunchPlan:
        """The plain plan, with the device the Mac checkout reads."""
        plan = super().plan(model, port, params)
        device = self._options(model, params).get("device", "mps")
        return replace(plan, env={**plan.env, "FIREREDTTS3_DEVICE": str(device)})
