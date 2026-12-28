"""Where something heard falls in the text it should say.

Word timings of a long recording are worked out a stretch at a time, and a stretch is handed the
text from where the one before it stopped, with more after it than it says. Listening to the
stretch (Qwen3-ASR) gives what it says in other words; matching those words to the text gives where
in the text each moment of the stretch is, and so where the stretch stops and which part of the text
each of its minute-long pieces says.

Words are compared lowercased, letters and digits only; a language written without spaces is
compared a character at a time. What was heard and does not match (a number said as words, a
misheard name) is counted forward from the last word that did.
"""

from __future__ import annotations

import bisect
import re
from difflib import SequenceMatcher

#: Written without spaces between words: compared a character at a time.
UNSPACED_CODES = frozenset({"zh", "yue", "ja", "th", "lo", "km", "my"})
#: Unmatched words heard after the last match that may still be counted into the text.
MAX_TRAILING_WORDS = 8

_WORD = re.compile(r"\w+", re.UNICODE)


def _words(text: str, unspaced: bool) -> tuple[list[str], list[int]]:
    """The text's words (lowercased) and where each starts in it."""
    words: list[str] = []
    starts: list[int] = []
    for match in _WORD.finditer(text):
        if unspaced:
            for offset, char in enumerate(match.group()):
                words.append(char.lower())
                starts.append(match.start() + offset)
        else:
            words.append(match.group().lower())
            starts.append(match.start())
    return words, starts


def text_positions(heard: str, text: str, positions: list[int], language: str | None = None) -> list[int]:
    """For each character position in ``heard`` (ascending), the position in ``text`` at the same
    moment: the start of the first word of ``text`` not yet said by then, or ``len(text)``.

    Positions in ``text`` only go forward, and a position at the end of ``heard`` counts at most
    ``MAX_TRAILING_WORDS`` unmatched words past the last matched one.
    """
    unspaced = (language or "").split("-")[0].lower() in UNSPACED_CODES
    heard_words, heard_starts = _words(heard, unspaced)
    text_words, text_starts = _words(text, unspaced)
    if not text_words:
        return [len(text) if position >= len(heard) else 0 for position in positions]

    def char_of(word_index: int) -> int:
        return len(text) if word_index >= len(text_words) else text_starts[word_index]

    pairs = [
        (block.a + offset, block.b + offset)
        for block in SequenceMatcher(None, heard_words, text_words, autojunk=False).get_matching_blocks()
        for offset in range(block.size)
    ]
    out: list[int] = []
    floor = 0
    for position in positions:
        # Heard words wholly before this position.
        said = bisect.bisect_left(heard_starts, position) if position < len(heard) else len(heard_words)
        if not pairs:
            # Nothing matched (another language, or nothing heard): by share of what was heard.
            index = round(len(text_words) * said / max(1, len(heard_words)))
        else:
            last = bisect.bisect_left(pairs, (said, -1)) - 1
            if last < 0:
                index = min(said, pairs[0][1])
            else:
                heard_index, text_index = pairs[last]
                beyond = said - heard_index - 1
                following = pairs[last + 1][1] if last + 1 < len(pairs) else len(text_words)
                index = text_index + 1 + min(beyond, MAX_TRAILING_WORDS, following - text_index - 1)
        index = max(floor, min(index, len(text_words)))
        floor = index
        out.append(char_of(index))
    return out
