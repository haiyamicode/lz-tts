"""Text that remembers where each character came from.

The spoken reader rewrites a text in many passes (fixed forms, units, numbers); the front end then
applies the classifier's readings (case, slashes, number modes) to spans of the text as written.
Every rewrite goes through ``Traced``, which keeps, for each character of the result, its index in
the source when it was carried over unchanged, else None (written by the reader). No diffing.
"""

from __future__ import annotations

import re
from typing import Callable, Optional, Union

# A protected span stands in the text as a placeholder until it is restored.
PLACEHOLDER_RE = re.compile("[A-Z]+")

Replacement = Union[str, Callable[[re.Match[str]], str]]


class Traced:
    __slots__ = ("text", "origin", "held")

    def __init__(
        self,
        text: str,
        origin: Optional[list[Optional[int]]] = None,
        held: Optional[dict[str, list[Optional[int]]]] = None,
    ):
        self.text = text
        self.origin = list(range(len(text))) if origin is None else origin
        # Placeholder -> the origin of the span it stands for, given back on restore.
        self.held = {} if held is None else held

    def sub(self, pattern: re.Pattern[str], repl: Replacement) -> "Traced":
        """``pattern.sub(repl, text)``, tracing what each match became."""
        edits = []
        for match in pattern.finditer(self.text):
            replacement = repl(match) if callable(repl) else match.expand(repl)
            if replacement == match.group(0):
                continue
            if PLACEHOLDER_RE.fullmatch(replacement):
                self.held[replacement] = self.origin[match.start() : match.end()]
            edits.append((match.start(), match.end(), replacement))
        return self.splice(edits)

    def splice(self, edits: list[tuple[int, int, str]]) -> "Traced":
        """Replace each (start, end) span with its words (in order, not overlapping)."""
        if not edits:
            return self
        pieces: list[str] = []
        origin: list[Optional[int]] = []
        cursor = 0
        for start, end, words in edits:
            pieces += [self.text[cursor:start], words]
            origin += self.origin[cursor:start]
            origin += [None] * len(words)
            cursor = end
        pieces.append(self.text[cursor:])
        origin += self.origin[cursor:]
        return Traced("".join(pieces), origin, self.held)

    def restore(self, protected: dict[str, str]) -> tuple["Traced", list[tuple[int, int, str]]]:
        """Put each protected span back where its placeholder stands, with the span's origin.

        Returns the restored text and (start, end, placeholder) of each span put back.
        """
        pieces: list[str] = []
        origin: list[Optional[int]] = []
        spans: list[tuple[int, int, str]] = []
        cursor = length = 0
        for match in PLACEHOLDER_RE.finditer(self.text):
            placeholder = match.group(0)
            value = protected[placeholder]
            pieces.append(self.text[cursor : match.start()])
            origin += self.origin[cursor : match.start()]
            length += match.start() - cursor
            spans.append((length, length + len(value), placeholder))
            pieces.append(value)
            origin += self.held[placeholder]
            length += len(value)
            cursor = match.end()
        if not spans:
            return self, spans
        pieces.append(self.text[cursor:])
        origin += self.origin[cursor:]
        return Traced("".join(pieces), origin, self.held), spans

    def source_span(self, start: int, end: int) -> Optional[tuple[int, int]]:
        """Where ``text[start:end]`` came from, if it was carried over whole from one stretch."""
        origin = self.origin[start:end]
        if not origin or None in origin or origin[-1] - origin[0] != end - start - 1:
            return None
        return origin[0], origin[-1] + 1


__all__ = ["PLACEHOLDER_RE", "Traced"]
