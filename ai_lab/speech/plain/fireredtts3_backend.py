"""FireRedTTS3 (Base) behind the shared speech contract.

It always clones: a request must carry a reference clip and its transcript.
Upstream is written for Nvidia cards (flash-attn, the device fixed to CUDA);
on the Mac its checkout carries a two-line local patch (`mac-local.patch`
beside it): the device from `FIREREDTTS3_DEVICE`, which the engine sets, and
PyTorch's own attention instead of flash-attn. Text normalisation is off: the
caller sends numbers already written as words.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

from ..contract import knob_request, language_choice, samples_of, validate_payload, wav_result

KNOBS = {"n_timesteps": (int, 1, 64), "inference_cfg": (float, 0.0, 10.0)}
DEFAULTS = {"n_timesteps": 10, "inference_cfg": 2.0}
# Upstream's own seed when none is given.
DEFAULT_SEED = 1234
LANGUAGES = {"romanian": "Romanian", "ro": "Romanian", "english": "English", "en": "English"}


class FireRedTts3Backend:
    """One FireRedTTS3 Base model, one line at a time."""

    def __init__(self, model_path: Path, default_language: str) -> None:
        from fireredtts3.core import FireRedTTS3

        if not (model_path / "fireredtts3_base").is_dir():
            raise ValueError("FireRedTTS3 folder holds no fireredtts3_base/")
        self.tts = FireRedTTS3(str(model_path), use_fasttext=False, use_wetext=False,
                               use_llm_tn=False)
        self.default_language = language_choice(default_language, LANGUAGES, None)
        if self.default_language is None:
            raise ValueError("FireRedTTS3 needs a default language (it detects none here)")
        self.model_name = model_path.name
        self.lock = Lock()

    def generate(self, body: dict) -> dict:
        """One line in the cloned voice, as base64 WAV; the answer names the seed and knobs."""
        import io

        import soundfile as sf
        import torch

        body, asked = knob_request(body, KNOBS)
        request = validate_payload(body, seed=True, reference=True)
        if body.get("model") not in (None, self.model_name):
            raise ValueError(f"this engine serves {self.model_name}")
        if request["speaker"] or request["instruction"]:
            raise ValueError("FireRedTTS3 Base takes neither a named voice nor an instruction; "
                             "clone one with reference audio")
        if request["reference_audio"] is None or not request["reference_text"]:
            raise ValueError("FireRedTTS3 needs reference_audio and reference_text to clone from")
        language = language_choice(request["language"], LANGUAGES, self.default_language)
        seed = DEFAULT_SEED if request["seed"] is None else request["seed"]
        used = {**DEFAULTS, **asked}
        samples, rate = sf.read(io.BytesIO(request["reference_audio"]), dtype="float32",
                                always_2d=True)
        prompt = torch.from_numpy(samples.mean(axis=1)).unsqueeze(0)
        with self.lock:
            wave, wave_rate = self.tts.generate(
                language=language, prompt_text=request["reference_text"], prompt_audio=prompt,
                prompt_audio_sr=rate, text=request["text"], do_tn=False, seed=seed, **used)
        result = wav_result(self.model_name, "fireredtts3", samples_of(wave), int(wave_rate))
        result["seed"] = seed
        result["settings"] = used
        return result
