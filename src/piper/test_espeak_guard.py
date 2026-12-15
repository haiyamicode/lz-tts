import pytest
from piper_phonemize import phonemize_espeak as raw_phonemize_espeak
from piper_phonemize import phonemize_espeak_with_mapping as raw_phonemize_with_mapping

from src.piper import espeak_guard
from src.piper.espeak_guard import EspeakCrashed, EspeakProcess


CRASH_ON_BOOM = """
import os, signal, sys
from multiprocessing.connection import Connection

conn = Connection(int(sys.argv[1]))
while True:
    try:
        name, args = conn.recv()
    except EOFError:
        break
    if args[0] == "boom":
        os.kill(os.getpid(), signal.SIGSEGV)
    if args[0] == "bad":
        conn.send((False, ("ValueError", "bad text")))
        continue
    conn.send((True, [[name, args[0]]]))
"""


def test_a_crash_fails_one_call_and_the_next_call_gets_a_new_child():
    guard = EspeakProcess(code=CRASH_ON_BOOM)
    assert guard.call("phonemize", "hello", "pt") == [["phonemize", "hello"]]
    first = guard._process
    with pytest.raises(EspeakCrashed, match="crashed.*-11"):
        guard.call("phonemize", "boom", "pt")
    assert guard.call("phonemize", "after", "pt") == [["phonemize", "after"]]
    assert guard._process is not first
    guard._stop()


def test_errors_raised_in_the_child_keep_their_type():
    guard = EspeakProcess(code=CRASH_ON_BOOM)
    with pytest.raises(ValueError, match="bad text"):
        guard.call("phonemize", "bad", "pt")
    guard._stop()


def test_the_guard_returns_what_espeak_returns():
    for text, voice in (("Bom dia, tudo bem?", "pt"), ("Custa *¾ hoje.", "pt"), ("Hello there.", "en-us")):
        assert espeak_guard.phonemize_espeak(text, voice) == raw_phonemize_espeak(text, voice)
        assert espeak_guard.phonemize_espeak_with_mapping(text, voice) == raw_phonemize_with_mapping(text, voice)


def test_the_12_15_crash_text_still_phonemizes():
    # espeak prints "Invalid phoneme code" on it and, in a big process, segfaults.
    text = "Custa *¾a© hoje."
    # The © goes; raw eSpeak read it as "símbolo de ..." ending in "ə ə ə".
    assert espeak_guard.phonemize_espeak(text, "pt") == raw_phonemize_espeak("Custa *¾a  hoje.", "pt")


def test_symbols_become_spaces_at_the_same_index() -> None:
    text = "Custa *¾a© hoje 🎉, 25°."
    cleaned = espeak_guard.speakable_text(text)
    assert cleaned == "Custa *¾a  hoje  , 25°."
    assert len(cleaned) == len(text)
