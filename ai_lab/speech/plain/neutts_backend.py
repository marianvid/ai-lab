"""NeuTTS (Neuphonic) with a fine-tuned backbone, behind the shared speech contract.

It always clones: a request must carry a reference clip and its transcript.
The backbone is a local folder (a fine-tune such as the Romanian one); the
codec is loaded by its Hugging Face name, `neuphonic/neucodec`, from the local
cache, because the package takes no local path for it. The engine runs it
offline (`HF_HUB_OFFLINE`), which also keeps the package's usage report off.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

from ..contract import (ReferenceFile, apply_seed, knob_request, samples_of, validate_payload,
                       wav_result)

SAMPLE_RATE = 24000
CODEC = "neuphonic/neucodec"
KNOBS = {"temperature": (float, 0.05, 2.0), "top_k": (int, 1, 1000)}
DEFAULTS = {"temperature": 1.0, "top_k": 50}
# How many encoded reference voices are remembered, so a voice is encoded once.
MAX_REFERENCES = 16


class NeuTtsBackend:
    """One NeuTTS backbone and its codec, one line at a time."""

    def __init__(self, model_path: Path, language: str) -> None:
        import torch
        from neutts import NeuTTS

        backbone = _backbone_folder(model_path)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tts = NeuTTS(backbone_repo=str(backbone), backbone_device=device,
                          codec_repo=CODEC, codec_device=device, language=language)
        self.model_name = model_path.name
        self.references: dict[str, object] = {}
        self.lock = Lock()

    def generate(self, body: dict) -> dict:
        """One line in the cloned voice, as base64 WAV."""
        import hashlib

        body, asked = knob_request(body, KNOBS)
        request = validate_payload(body, seed=True, reference=True)
        if body.get("model") not in (None, self.model_name):
            raise ValueError(f"this engine serves {self.model_name}")
        if request["speaker"] or request["instruction"]:
            raise ValueError("NeuTTS takes neither a named voice nor an instruction; "
                             "clone one with reference audio")
        if request["language"] not in ("Auto", "Romanian", "romanian", "ro"):
            raise ValueError("this NeuTTS backbone speaks Romanian only")
        if request["reference_audio"] is None or not request["reference_text"]:
            raise ValueError("NeuTTS needs reference_audio and reference_text to clone from")
        used = {**DEFAULTS, **asked}
        key = hashlib.sha256(request["reference_audio"]).hexdigest()
        with self.lock:
            if key not in self.references:
                with ReferenceFile(request["reference_audio"]) as reference:
                    self.references[key] = self.tts.encode_reference(reference)
                while len(self.references) > MAX_REFERENCES:
                    self.references.pop(next(iter(self.references)))
            apply_seed(request["seed"])
            wave = self.tts.infer(request["text"], self.references[key],
                                  request["reference_text"], **used)
        result = wav_result(self.model_name, "neutts", samples_of(wave), SAMPLE_RATE)
        result["seed"] = request["seed"]
        result["settings"] = used
        return result


def _backbone_folder(model_path: Path) -> Path:
    """The folder holding the backbone's config: the model's own, or its one checkpoint."""
    if (model_path / "config.json").is_file():
        return model_path
    found = sorted(path.parent for path in model_path.glob("checkpoint-*/config.json"))
    if len(found) != 1:
        raise ValueError("NeuTTS folder must hold config.json, or exactly one checkpoint-*/")
    return found[0]
