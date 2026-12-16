"""Word timestamps aligned on the spoken text land on the written text."""

import asyncio
import io
import re

import numpy as np
import pytest
import soundfile as sf

from . import server
from .server import InferenceResult, SynthesizeRequest, _source_word_timestamps, _word_timestamp
from .take_stream import StreamingMp3Encoder


def aligned(spoken, pattern=r"\S+"):
    """One aligned unit per spoken word, word n spoken from n to n + 1 seconds."""
    return [
        {"source_start": m.start(), "source_end": m.end(), "start_seconds": float(n), "end_seconds": n + 1.0}
        for n, m in enumerate(re.finditer(pattern, spoken))
    ]


def timestamps(text, spoken, pattern=r"\S+"):
    words = _source_word_timestamps(text, spoken, aligned(spoken, pattern))
    return [(t["text"], t["start"], t["end"]) for t in (_word_timestamp(text, w) for w in words)]


def test_number_words_are_one_timestamp_on_the_number():
    assert timestamps("She was born in 1987 and moved.", "She was born in nineteen eighty-seven and moved.") == [
        ("She", 0, 1), ("was", 1, 2), ("born", 2, 3), ("in", 3, 4), ("1987", 4, 6), ("and", 6, 7), ("moved.", 7, 8),
    ]


def test_symbols_read_after_the_number_stay_on_its_token():
    assert timestamps("Prices rose 3.5% to $1,299.", "Prices rose three point five percent to one thousand, "
                      "two hundred and ninety-nine dollars.") == [
        ("Prices", 0, 1), ("rose", 1, 2), ("3.5%", 2, 6), ("to", 6, 7), ("$1,299.", 7, 14),
    ]


def test_unspaced_text_maps_each_number():
    assert timestamps("会议在3月15日开始。", "会议在三月十五日开始。", r".") == [
        ("会", 0, 1), ("议", 1, 2), ("在", 2, 3), ("3", 3, 4), ("月", 4, 5), ("15", 5, 7), ("日", 7, 8),
        ("开", 8, 9), ("始", 9, 10), ("。", 10, 11),
    ]


def test_character_tokens_move_past_a_spoken_number():
    spoken = "in nineteen eighty-seven ok"
    words = aligned(spoken)
    for word in words:
        start, end = word["source_start"], word["source_end"]
        word["tokens"] = [
            {"source_start": i, "source_end": i + 1, "start_seconds": word["start_seconds"] + (i - start) / 10,
             "end_seconds": word["start_seconds"] + (i + 1 - start) / 10}
            for i in range(start, end)
        ]
    text = "in 1987 ok"
    mapped = [_word_timestamp(text, w) for w in _source_word_timestamps(text, spoken, words)]
    tokens = [[(t["text"], t["charStart"], t["start"]) for t in w["tokens"]] for w in mapped]
    assert tokens == [
        [("i", 0, 0.0), ("n", 1, 0.1)],
        [("1987", 3, 1.0)],  # spoken-only characters: one token over the written number
        [("o", 8, 3.0), ("k", 9, 3.1)],
    ]


def test_a_streamed_take_is_timed_on_all_of_its_audio(monkeypatch):
    """A take streamed as it was made has no Xing frame; the aligner still gets all of it."""
    rate = 48000
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, rate // 2)
    audio = np.concatenate([noise, np.zeros(5 * rate)]).astype(np.float32)

    async def stream():
        encoder = StreamingMp3Encoder(rate)
        for piece in np.array_split(audio, 7):
            await encoder.write(piece)
        return await encoder.finish()

    take = asyncio.run(stream())
    # Takes were VBR, and libsndfile took one's length from its first frame's
    # bitrate (under a second of 5.5 s here, the aligner then got the start only).
    # Speech is CBR now (T-98), so the estimate holds; the aligner must decode
    # all of it whichever way the take was made.
    assert sf.info(io.BytesIO(take)).duration == pytest.approx(5.5, abs=0.1)

    aligned_seconds = []

    async def timed_words(text, samples, sample_rate, *_):
        aligned_seconds.append(len(samples) / sample_rate)
        return []

    monkeypatch.setattr(server, "_timed_words", timed_words)
    result = InferenceResult(kind="audio", content_type="audio/mpeg", audio=take)
    asyncio.run(server._add_word_timestamps(result, SynthesizeRequest(text="Hello there.", timestamps=True)))
    assert aligned_seconds == [pytest.approx(5.5, abs=0.06)]
