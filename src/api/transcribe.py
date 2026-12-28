"""Speech-to-text for the ``transcribe`` task, with Qwen3-ASR-0.6B.

The model runs in its own GPU process (``transcribe_worker_main``, see
model_workers.py), separate from the synthesis engines. The API decodes the input to 16 kHz mono and force-aligns the
transcript for word timestamps with the shared CTC aligner (server.py
``_align_words``), so no second alignment model is loaded.

Weights are the pre-baked ``data/qwen3-asr-0.6b`` snapshot (uploaded with
scripts/upload_data.py --model qwen3-asr-0.6b).
"""

from __future__ import annotations

import re

from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, Field, model_validator

from .language_id import LanguageInputError, decode_audio_16k_mono

SAMPLE_RATE = 16000
# Longest inline (audio_base64) clip decoded; a URL is streamed, as long as it is.
MAX_SECONDS = 3600.0
# Audio is transcribed in pieces of about this long, cut where it is quietest: its attention memory
# grows with the square of the piece (10 minutes at once: 11.6 GB, in 60 s pieces: 3.5).
CHUNK_SECONDS = 60.0
CHUNK_BATCH_SIZE = 4
# The most tokens the model writes for one piece: only a ceiling, never a target. 4096 is what Qwen3-ASR
# itself allows on its vLLM path, enough for its longest input (20 minutes); a lower one cuts a
# piece's words off at the end, silently.
MAX_NEW_TOKENS = 4096
# Written without spaces between words, so nothing goes between their pieces.
_UNSPACED_CODES = frozenset({"zh", "yue", "ja", "th"})
DEFAULT_MODEL_DIR = "data/qwen3-asr-0.6b"

# ISO 639-1 (plus the few codes Qwen uses with a non-ISO name) -> the language
# names Qwen3-ASR accepts for ``language=``. Codes not listed are auto-detected.
_QWEN_NAMES: dict[str, str] = {
    "zh": "Chinese",
    "yue": "Cantonese",
    "en": "English",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "tl": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}
_CODES_BY_NAME = {name: code for code, name in _QWEN_NAMES.items() if code != "tl"}


class TranscribeInputError(ValueError):
    """The transcribe request cannot be served (bad input, undecodable audio)."""


class TranscribeRequest(BaseModel):
    """Input for the ``transcribe`` operation (one audio clip)."""

    audio_url: str | None = None
    audio_base64: str | None = None
    # BCP-47 locale or language code ("vi", "vi-VN"); omitted means auto-detect.
    language: str | None = None
    # Word and character timestamps (force-aligned on the decoded audio); on by default.
    timestamps: bool = True
    # One stretch of a long recording, each its own task (``audio_url`` only): the stretch whose
    # boundaries are near ``start_seconds`` and ``end_seconds`` (none: the recording's end), each
    # cut at the quietest moment of the ``cut_seconds`` before it, so the stretches either side of
    # a boundary, read apart, meet at the same sample. Its words are timed in the whole recording.
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)
    cut_seconds: float = Field(default=20.0, ge=0, le=120)

    @model_validator(mode="after")
    def _stretch(self) -> "TranscribeRequest":
        if (self.start_seconds is not None or self.end_seconds is not None) and not self.audio_url:
            raise ValueError("start_seconds and end_seconds read a stretch of audio_url")
        if self.start_seconds is not None and self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be after start_seconds")
        return self


class ForceAlignRequest(BaseModel):
    """Input for the ``force-align`` operation: one audio clip and what it says.

    What it says is either plain ``text`` or the ``ssml`` it was synthesized
    from, with the ``voice_id`` and ``language_override`` of that synthesis:
    those pick how numbers are read, so a clip this worker spoke is timed the
    same way whether its words are aligned now or were aligned as it was made.
    """

    audio_url: str | None = None
    audio_base64: str | None = None
    # Empty only for a stretch (below) handed what is left of a text already all said.
    text: str | None = Field(default=None, max_length=100_000)
    ssml: str | None = Field(default=None, min_length=1, max_length=100_000)
    # BCP-47 locale or language code; a hint for the aligner, omitted means detected from the text.
    language: str | None = None
    # The voice that spoke it: its configured locale reads the numbers an unspecified language can't.
    voice_id: str | None = None
    # Whether ``language`` was the caller's own choice, as on a synthesis request.
    language_override: bool = False
    # One stretch of a long recording, as for ``transcribe`` (``audio_url`` and ``text`` only): its
    # words are timed in the whole recording, their characters in ``text``.
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)
    cut_seconds: float = Field(default=20.0, ge=0, le=120)
    # ``text`` runs on past what this stretch says: the stretch is listened to, to find where in
    # ``text`` it stops (src/api/text_match.py), and ``charEnd`` says where.
    partial_text: bool = False

    @model_validator(mode="after")
    def _exactly_one_text(self) -> "ForceAlignRequest":
        if (self.text is None) == (self.ssml is None):
            raise ValueError("Provide exactly one of 'text' or 'ssml'")
        stretch = self.start_seconds is not None or self.end_seconds is not None
        if stretch and (not self.audio_url or self.text is None):
            raise ValueError("start_seconds and end_seconds time a stretch of audio_url against text")
        if self.partial_text and not stretch:
            raise ValueError("partial_text is for a stretch (start_seconds, end_seconds)")
        if self.text == "" and not stretch:
            raise ValueError("'text' is empty")
        if self.start_seconds is not None and self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be after start_seconds")
        return self


def qwen_language(language: str | None) -> str | None:
    """Qwen's language name for a locale or code, or None to let the model detect it."""
    if not language:
        return None
    base = language.replace("_", "-").split("-", 1)[0].lower()
    return _QWEN_NAMES.get(base)


def language_code(qwen_name: str | None) -> str | None:
    """The ISO code for a language name Qwen reports (``"Vietnamese"`` -> ``"vi"``)."""
    if not qwen_name:
        return None
    return _CODES_BY_NAME.get(qwen_name.strip())


def spoken_language(pieces: list[tuple[str | None, str]]) -> str | None:
    """The language most of the text is in, of each piece's (language, text)."""
    lengths: dict[str, int] = {}
    for language, text in pieces:
        if language:
            lengths[language] = lengths.get(language, 0) + len(text)
    return max(lengths, key=lengths.__getitem__) if lengths else None


_HAS_WORD = re.compile(r"\w", re.UNICODE)


def join_chunks(texts: list[str], code: str | None) -> tuple[str, list[tuple[str, int]]]:
    """The pieces' texts as one, in order, with each piece's trimmed text and where it starts in it."""
    gap = "" if code in _UNSPACED_CODES else " "
    joined = ""
    starts: list[tuple[str, int]] = []
    for text in map(str.strip, texts):
        # A piece of near silence (the moment left after the last pause) comes back as a lone mark
        # of punctuation; there are no words in it to keep.
        if not _HAS_WORD.search(text):
            text = ""
        if joined and text:
            joined += gap
        starts.append((text, len(joined)))
        joined += text
    return joined, starts


def shift_words(words: list[dict[str, Any]], seconds: float, chars: int) -> list[dict[str, Any]]:
    """One piece's word timings (and their tokens') moved to its place in the whole recording and text."""
    return [
        {
            **word,
            "start": round(word["start"] + seconds, 3),
            "end": round(word["end"] + seconds, 3),
            "charStart": word["charStart"] + chars,
            "charEnd": word["charEnd"] + chars,
            **({"tokens": shift_words(word["tokens"], seconds, chars)} if word.get("tokens") else {}),
        }
        for word in words
    ]


def decode_transcribe_audio(audio: bytes) -> np.ndarray:
    """Decode the request's audio to float32 16 kHz mono, at most MAX_SECONDS long."""
    try:
        return decode_audio_16k_mono(audio, max_seconds=MAX_SECONDS)
    except LanguageInputError as exc:
        raise TranscribeInputError(str(exc).replace("Language identification", "Transcription")) from exc


def _torch_dtype(name: str) -> torch.dtype:
    dtypes = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    if name not in dtypes:
        raise ValueError(f"unsupported transcribe dtype: {name}")
    return dtypes[name]


class QwenTranscriber:
    """Qwen3-ASR loaded once in the speech GPU process."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, device: str = "cuda:0", dtype: str = "float16"):
        self.model_dir = str(model_dir)
        self.device = device
        self.dtype = _torch_dtype(dtype)
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from qwen_asr import Qwen3ASRModel

        self._model = Qwen3ASRModel.from_pretrained(
            self.model_dir,
            dtype=self.dtype,
            device_map=self.device,
            max_inference_batch_size=CHUNK_BATCH_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
        )

    def transcribe(self, audio: np.ndarray, language: str | None) -> dict[str, Any]:
        """Return {text, language (Qwen's name), languageCode, pieces}; audio is float32 16 kHz mono.

        ``pieces``: each piece's {text, charStart (in ``text``), startSample, endSample}, for its
        words to be timed on its own audio.
        """
        from qwen_asr.inference.utils import split_audio_into_chunks

        self.load()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        chunks = [part for part, _ in split_audio_into_chunks(audio, SAMPLE_RATE, CHUNK_SECONDS)]
        results = self._model.transcribe(
            audio=[(chunk, SAMPLE_RATE) for chunk in chunks],
            language=[qwen_language(language)] * len(chunks),
        )
        spoken = spoken_language([(result.language, result.text or "") for result in results])
        code = language_code(spoken)
        text, starts = join_chunks([result.text or "" for result in results], code)
        ends = np.cumsum([len(chunk) for chunk in chunks]).tolist()
        return {
            "text": text,
            "language": spoken,
            "languageCode": code,
            "pieces": [
                {"text": piece, "charStart": start, "startSample": end - len(chunk), "endSample": end}
                for (piece, start), chunk, end in zip(starts, chunks, ends)
                if piece
            ],
        }
