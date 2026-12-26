"""What the plain speech engines share: the speech host, one backend, its options.

A plain speech engine runs `speech/plain/server.py` with one `--backend`, has no
editor page of its own, and reserves the memory its configuration names for
each model (`memory_reservation_mb`), because the runtimes hold far more than
their weights. Its model's options become command-line flags: each name in
`option_flags` that the model's options carry is passed as `--<name>` with
dashes. Its own knobs (`knobs`) are what a request may carry beside the
contract's fields, named in `speech_form` as `knobs` with their ranges.
"""
from __future__ import annotations

from ...types import ModelSet, Task
from ..base import SPEECH_PATHS, LaunchPlan
from ..isolated import ConfiguredEngine, model_directory, script_env


class PlainSpeechEngine(ConfiguredEngine):
    """One `speech/plain/server.py` backend, without an editor page."""

    backend = ""                       # the server's --backend name
    has_editor_page = False
    reserves_memory = True
    task = Task.SPEECH_SYNTHESIS
    paths = SPEECH_PATHS
    script = ("speech", "plain", "server.py")
    option_flags: tuple[str, ...] = ()
    # What the speech page and a caller read (see `speech_form`).
    seed_supported = False
    reference_supported = False
    reference_required = False
    speaker_visible = False
    instruction_visible = False
    knobs: dict[str, tuple[type, float, float]] = {}

    def speech_form(self, model_name: str) -> dict:
        """What a request may carry for this engine, with each knob's range."""
        return {"instruction_required": False, "instruction_visible": self.instruction_visible,
                "language_visible": True, "speaker_visible": self.speaker_visible,
                "seed_supported": self.seed_supported,
                "reference_supported": self.reference_supported,
                "reference_required": self.reference_required,
                "knobs": {name: {"type": kind.__name__, "min": lowest, "max": highest}
                          for name, (kind, lowest, highest) in self.knobs.items()}}

    def plan(self, model: ModelSet, port: int, params: dict) -> LaunchPlan:
        """The speech host with this engine's backend and the model's options."""
        options = self._options(model, params)
        argv = [self.binary, self.server, "--backend", self.backend,
                "--model-path", model_directory(model), "--port", str(port)]
        for name in self.option_flags:
            if name in options:
                argv += ["--" + name.replace("_", "-"), str(options[name])]
        return LaunchPlan(argv=argv, env=script_env())
