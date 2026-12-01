"""ASR backends. v0.1 ships one: faster-whisper (pip install 'wastevoice-lab[asr]').

Any callable `(audio_path: str, language: str | None) -> str` can be used as a
backend, so other ASR systems (wav2vec2, API services) can be plugged in later.
"""
from __future__ import annotations

from typing import Callable, Optional

Transcriber = Callable[[str, Optional[str]], str]

# Whisper language codes: Indonesian "id", Javanese "jw", Sundanese "su".
# Note: Whisper's zero-shot quality for Javanese/Sundanese is weak; expect high
# baseline WER and consider a fine-tuned model for those languages.


def whisper_transcriber(model_name: str = "small", device: str = "cpu", compute_type: str = "int8") -> Transcriber:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install ASR support: pip install 'wastevoice-lab[asr]'") from exc

    model = WhisperModel(model_name, device=device, compute_type=compute_type)

    def transcribe(path: str, language: Optional[str] = None) -> str:
        segments, _ = model.transcribe(path, language=language or None, beam_size=5)
        return " ".join(s.text.strip() for s in segments).strip()

    return transcribe
