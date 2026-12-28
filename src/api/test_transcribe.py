from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.api.transcribe import (
    DEFAULT_MODEL_DIR,
    QwenTranscriber,
    TranscribeInputError,
    decode_transcribe_audio,
    language_code,
    qwen_language,
)

_CLIP = Path("local/samples/vi/mautiengviet.mp3")


def test_qwen_language_maps_locales_and_codes():
    assert qwen_language("vi-VN") == "Vietnamese"
    assert qwen_language("zh_CN") == "Chinese"
    assert qwen_language("yue") == "Cantonese"
    assert qwen_language("fil-PH") == "Filipino"
    assert qwen_language("tl") == "Filipino"


def test_qwen_language_auto_detects_when_unset_or_unsupported():
    assert qwen_language(None) is None
    assert qwen_language("") is None
    assert qwen_language("sw-KE") is None


def test_language_code_maps_qwen_names_back_to_iso():
    assert language_code("Vietnamese") == "vi"
    assert language_code("Filipino") == "fil"
    assert language_code("Cantonese") == "yue"
    assert language_code("Klingon") is None
    assert language_code(None) is None


def test_decode_rejects_empty_and_undecodable_input():
    with pytest.raises(TranscribeInputError):
        decode_transcribe_audio(b"")
    with pytest.raises(TranscribeInputError):
        decode_transcribe_audio(b"not audio at all")


@pytest.mark.skipif(
    not Path(DEFAULT_MODEL_DIR, "model.safetensors").exists() or not _CLIP.exists(),
    reason="Qwen3-ASR weights under data/qwen3-asr-0.6b or the Vietnamese sample clip are missing",
)
def test_qwen_transcribes_vietnamese_clip():
    audio = decode_transcribe_audio(_CLIP.read_bytes())
    assert audio.dtype == np.float32
    assert len(audio) / 16000 > 30

    result = QwenTranscriber(DEFAULT_MODEL_DIR, device="cuda:0", dtype="float16").transcribe(audio, "vi-VN")

    assert result["language"] == "Vietnamese"
    assert result["languageCode"] == "vi"
    words = result["text"].lower().replace(".", " ").replace(",", " ").split()
    assert " ".join(words[:4]) == "khám phá vũ trụ"
    assert len(words) > 100


def test_pieces_join_with_spaces_only_where_the_language_has_them() -> None:
    from src.api.transcribe import join_chunks

    text, starts = join_chunks([" The town met. ", "", "It voted."], "en")
    assert text == "The town met. It voted."
    assert [text[start : start + len(piece)] for piece, start in starts if piece] == ["The town met.", "It voted."]
    assert join_chunks(["町は集まった。", "投票した。"], "ja")[0] == "町は集まった。投票した。"


def test_a_piece_s_word_times_move_to_its_place_in_the_recording() -> None:
    from src.api.transcribe import shift_words

    word = {"word": "It", "start": 0.5, "end": 0.7, "charStart": 0, "charEnd": 2}
    [moved] = shift_words([{**word, "tokens": [{**word, "word": "I", "charEnd": 1}]}], 60.0, 14)
    assert (moved["start"], moved["end"], moved["charStart"], moved["charEnd"]) == (60.5, 60.7, 14, 16)
    assert (moved["tokens"][0]["start"], moved["tokens"][0]["charEnd"]) == (60.5, 15)


def test_the_language_is_the_one_most_of_the_text_is_in() -> None:
    from src.api.transcribe import spoken_language

    assert spoken_language([("English", "Hi."), ("Spanish", "Buenas noches a todos."), (None, "")]) == "Spanish"
    assert spoken_language([(None, "")]) is None


def test_a_long_recording_goes_in_as_pieces_that_together_are_all_of_it() -> None:
    from types import SimpleNamespace

    from src.api.transcribe import CHUNK_SECONDS, SAMPLE_RATE, QwenTranscriber

    asked = {}

    def transcribe(audio, language):
        asked.update(audio=audio, language=language)
        return [SimpleNamespace(text=f"part {i}", language="English") for i in range(len(audio))]

    transcriber = QwenTranscriber()
    transcriber._model = SimpleNamespace(transcribe=transcribe)
    seconds = 200
    result = transcriber.transcribe(np.zeros(seconds * SAMPLE_RATE, dtype=np.float32), "en-US")
    lengths = [len(piece) / SAMPLE_RATE for piece, _ in asked["audio"]]
    assert sum(lengths) == seconds
    assert max(lengths) <= CHUNK_SECONDS + 5
    assert asked["language"] == ["English"] * len(lengths)
    assert result["text"] == " ".join(f"part {i}" for i in range(len(lengths)))
    for piece in result["pieces"]:
        assert result["text"][piece["charStart"] :].startswith(piece["text"])
    assert result["pieces"][0]["startSample"] == 0
    assert result["pieces"][-1]["endSample"] == seconds * SAMPLE_RATE


def test_a_piece_of_silence_heard_as_a_lone_full_stop_adds_nothing():
    from src.api.transcribe import join_chunks

    text, starts = join_chunks(["your personal brand.", ".", "You have to"], "en")
    assert text == "your personal brand. You have to"
    assert [piece for piece, _ in starts] == ["your personal brand.", "", "You have to"]
