"""Written forms a TTS model would read wrong, rewritten as they are said.

Only the spoken text changes; callers that show or time the text keep the original.
"""

from __future__ import annotations

import re

_LETTER = r"[^\W\d_]"

# A slash between two words ("Tolstoy/Tolstoi", "and/or", "he / she"). Not part of a URL, a
# domain, a path or an e-mail ("example.com/about", "/usr/bin", "user@host/x"), not a unit
# ("km/h", "m/s": one-letter sides), and not between numbers (dates, fractions).
_WORD_SLASH_RE = re.compile(
    rf"(?<![\w/.:@\\]){_LETTER}{{2,}}(?:\s*/\s*{_LETTER}{{2,}})+(?![\w/@\\]|\.{_LETTER})"
)
_SLASH_RE = re.compile(r"\s*/\s*")
_ENDS_WITH_NUMBER_RE = re.compile(r"\d\s*$")


def speakable_word_slashes(text: str) -> str:
    """Read a slash between words as a short pause: "Tolstoy/Tolstoi" -> "Tolstoy, Tolstoi".

    A unit after a number ("120 mg/dL") keeps its slash: number reading says it as "per".
    """

    def replace(match: re.Match[str]) -> str:
        if _ENDS_WITH_NUMBER_RE.search(text, 0, match.start()):
            return match.group(0)
        return _SLASH_RE.sub(", ", match.group(0))

    return _WORD_SLASH_RE.sub(replace, text)

