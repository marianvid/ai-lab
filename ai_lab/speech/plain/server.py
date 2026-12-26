#!/usr/bin/env python3
"""HTTP host for the plain speech backends: Piper, OmniVoice, dots.tts, FireRedTTS3, NeuTTS.

One backend per process, named by `--backend`, with AI-Lab's speech JSON
contract (`speech.contract`) on `--port`, answered by `engine_host.http_host`.
They have no editor page. Each backend's module is imported only when that
backend is asked for: each runs in its own environment, which holds only its
own runtime.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from ai_lab.engine_host.http_host import Generator, serve
from ai_lab.speech.contract import MAX_REQUEST_BYTES, PATH


def main() -> None:
    """Load the plain speech backend named on the command line, and answer."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=tuple(_BUILDERS), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--default-voice")
    parser.add_argument("--default-language", default="Auto")
    parser.add_argument("--language")
    args = parser.parse_args()
    backend = _BUILDERS[args.backend](args, parser)
    serve(backend, args.port, max_body_bytes=MAX_REQUEST_BYTES, request_path=PATH,
          noun="speech")


def _piper(args, parser: argparse.ArgumentParser) -> Generator:
    from ai_lab.speech.plain.piper_backend import PiperBackend

    if not args.default_voice:
        parser.error("Piper requires --default-voice")
    return PiperBackend(args.model_path, args.default_voice)


def _omnivoice(args, _parser: argparse.ArgumentParser) -> Generator:
    from ai_lab.speech.plain.omnivoice_backend import OmniVoiceBackend

    return OmniVoiceBackend(args.model_path, args.default_language)


def _dots(args, _parser: argparse.ArgumentParser) -> Generator:
    from ai_lab.speech.plain.dots_backend import DotsBackend

    return DotsBackend(args.model_path, args.default_language)


def _fireredtts3(args, _parser: argparse.ArgumentParser) -> Generator:
    from ai_lab.speech.plain.fireredtts3_backend import FireRedTts3Backend

    return FireRedTts3Backend(args.model_path, args.default_language)


def _neutts(args, parser: argparse.ArgumentParser) -> Generator:
    from ai_lab.speech.plain.neutts_backend import NeuTtsBackend

    if not args.language:
        parser.error("NeuTTS requires --language (an eSpeak code)")
    return NeuTtsBackend(args.model_path, args.language)


# How each backend is built, by its `--backend` name.
_BUILDERS: dict[str, Callable[[argparse.Namespace, argparse.ArgumentParser], Generator]] = {
    "piper": _piper, "omnivoice": _omnivoice, "dots": _dots,
    "fireredtts3": _fireredtts3, "neutts": _neutts}


if __name__ == "__main__":
    main()
