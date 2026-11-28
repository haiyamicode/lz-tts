"""The text front end in context: numbers, all-caps words and slashes read the way the text means them.

One classifier call per batch of texts decides every span (``piper.semantic_classifier``, passed
in as ``classifier`` so this package imports no model code):

- number: ``verbalize_spoken_text`` reads each number in its mode (cardinal, year, ordinal, digits).
- caps: an all-caps word is written lower-case (a shouted or headline word), Title-case (a name,
  a sentence start) or kept in capitals (an acronym, read letter by letter).
- slash: a slash between words becomes a short pause (he/she -> "he, she"; never "or"), a space
  (AC/DC), the language's "per" ($5/month; a unit after it is read out: 18 nghìn/kg -> "một ki lô
  gam") or stays (/usr/bin, URLs).

Spans are found and classified on the text as written; the number reader runs first and the case
and slash rewrites apply to what it left unchanged (a slash a fixed form already read, 60 km/h,
is not touched).
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

from .engine import unit_word, verbalize_spoken_text

PER_WORDS = {
    "en": "per",
    "vi": "một",
    "es": "por",
    "pt": "por",
    "it": "al",
    "fr": "par",
    "de": "pro",
    "nl": "per",
    "id": "per",
}
SLASH_REWRITES = {"comma": ", ", "join": " "}
FACETS = ("number", "caps", "slash")


def _base_language(language: Optional[str]) -> str:
    return re.split(r"[-_]", language or "")[0].lower()


def _lower(word: str, language: str) -> str:
    if language in ("tr", "az"):
        word = word.replace("I", "ı").replace("İ", "i")
    return word.lower()


_UNIT_AFTER_SLASH = re.compile(r"°?[^\W\d_]+")
_ANCHOR = 8  # characters that must agree to resync after a rewritten stretch
_SOURCE_REACH = 256  # how far a rewritten stretch of the source may run
_TARGET_REACH = 2048  # how far its rewrite may run (a long digit string read digit by digit)


def _resync(source: str, target: str, i: int, j: int) -> Optional[tuple[int, int]]:
    """The first place after a rewrite where ``source`` and ``target`` run together again.

    Rewrites are local (a number, a unit), so the earliest source position whose next
    ``_ANCHOR`` characters reappear soon after in the target is where the texts agree again.
    """
    for a in range(i, min(len(source), i + _SOURCE_REACH)):
        key = source[a : a + _ANCHOR]
        if len(key) < _ANCHOR:  # the source's tail: it must end the target
            start = len(target) - len(key)
            if start >= j and target.endswith(key):
                return a, start
            continue
        b = target.find(key, j, j + _TARGET_REACH + _ANCHOR)
        if b >= 0:
            return a, b
    return None


def _char_map(source: str, target: str) -> list[Optional[int]]:
    """For each character of ``source``, its position in ``target`` when it survived unchanged.

    ``target`` is ``source`` with local rewrites; a linear walk (difflib is quadratic on long,
    repetitive texts) maps the characters both share in order.
    """
    if source == target:
        return list(range(len(source)))
    mapping: list[Optional[int]] = [None] * len(source)
    i = j = 0
    while i < len(source) and j < len(target):
        if source[i] == target[j]:
            mapping[i] = j
            i += 1
            j += 1
            continue
        found = _resync(source, target, i, j)
        if found is None:
            break
        i, j = found
    return mapping


def _surviving_span(mapping: list[Optional[int]], start: int, end: int) -> Optional[tuple[int, int]]:
    """Where ``source[start:end]`` lies in the target, if every character survived in one piece."""
    positions = mapping[start:end]
    if not positions or any(p is None for p in positions):
        return None
    if positions[-1] - positions[0] != end - start - 1:
        return None
    return positions[0], positions[-1] + 1


def _rewrite(spoken: str, text: str, language: str, caps, slashes) -> str:
    """Apply the case and slash readings to the spoken text, on spans it kept as written."""
    mapping = _char_map(text, spoken)
    edits: list[tuple[int, int, str]] = []
    for start, end, case in caps:
        if case == "caps":
            continue
        span = _surviving_span(mapping, start, end)
        if span is None:
            continue
        word = spoken[span[0] : span[1]]
        lowered = _lower(word, language)
        edits.append((*span, lowered if case == "lower" else word[0] + lowered[1:]))
    for start, end, reading in slashes:
        replacement = SLASH_REWRITES.get(reading)
        if reading == "per" and language in PER_WORDS:
            replacement = f" {PER_WORDS[language]} "
        if replacement is None:
            continue
        for position in range(start, end):
            if text[position] != "/" or mapping[position] is None:
                continue
            target, cut, spoken_slash = mapping[position], mapping[position] + 1, replacement
            if reading == "per":
                unit = _UNIT_AFTER_SLASH.match(text, position + 1)
                word = unit_word(unit.group(0), language) if unit else None
                span = _surviving_span(mapping, *unit.span()) if word else None
                if span is not None and span[0] == cut:
                    spoken_slash, cut = f"{replacement}{word}", span[1]
            edits.append((target, cut, spoken_slash))
    if not edits:
        return spoken
    edits.sort()
    out, cursor = [], 0
    for start, end, replacement in edits:
        if start < cursor:  # a slash inside a case-rewritten word cannot happen; keep the first edit
            continue
        out += [spoken[cursor:start], replacement]
        cursor = end
    out.append(spoken[cursor:])
    return re.sub(r" {2,}", " ", "".join(out))


def verbalize_in_context(
    items: Sequence[tuple[str, Optional[str]]],
    classifier: Any,
    facets: Sequence[str] = FACETS,
) -> list[str]:
    """The spoken text of each (text, language), every facet decided in one classifier batch.

    ``classifier`` is a ``piper.semantic_classifier.SemanticClassifierRunner``: ``analyze_many``
    decides the spans of the written texts; a number the reader only sees after a fixed form
    moved it is classified on the reader's text with ``classify``.
    """
    analyses = classifier.analyze_many(list(items), [facet for facet in facets if facet in FACETS])
    out = []
    for (text, language), analysis in zip(items, analyses):
        base = _base_language(language)
        modes = {(start, end): mode for start, end, mode in analysis.numbers}

        def number_modes(display: str, spans: list[tuple[int, int]]) -> list[str]:
            mapping = _char_map(display, text)
            picked: list[Optional[str]] = []
            missing = []
            for start, end in spans:
                span = _surviving_span(mapping, start, end)
                mode = modes.get(span) if span is not None else None
                if mode is None:
                    missing.append((start, end))
                picked.append(mode)
            if missing:
                labels = iter(classifier.classify([(display, language, [("number", a, b) for a, b in missing])])[0])
                picked = [mode if mode is not None else next(labels) for mode in picked]
            return picked

        spoken = verbalize_spoken_text(text, base, number_modes) if "number" in facets else text
        out.append(_rewrite(spoken, text, base, analysis.caps, analysis.slashes))
    return out


__all__ = ["FACETS", "PER_WORDS", "verbalize_in_context"]
