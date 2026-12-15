"""The text front end in context: numbers, all-caps words and slashes read the way the text means them.

One classifier call per batch of texts decides every span (``piper.semantic_classifier``, passed
in as ``classifier`` so this package imports no model code):

- number: ``verbalize_spoken_text`` reads each number in its mode (cardinal, year, ordinal, digits).
- caps: an all-caps word is written lower-case (a shouted or headline word), Title-case (a name,
  a sentence start) or kept in capitals (an acronym, read letter by letter).
- slash: a slash between words becomes a short pause (he/she -> "he, she"; never "or"), a space
  (AC/DC), the language's "per" ($5/month; a unit after it is read out: 18 nghìn/kg -> "một ki lô
  gam") or stays (/usr/bin, URLs).
- roman: a Roman numeral is read as a number (World War II, Henry VIII, XIXe siècle; ``roman``
  has each language's words) or stays (the pronoun I, vitamin C, CD). A numeral read as a number
  is not touched by its caps reading.

Spans are found and classified on the text as written; the number reader runs first and the case
and slash rewrites apply to what it left unchanged (a slash a fixed form already read, 60 km/h,
is not touched).
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

from .engine import unit_word, verbalize_spoken_traced
from .roman import roman_words
from .traced import Traced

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
FACETS = ("number", "caps", "slash", "roman")


def _base_language(language: Optional[str]) -> str:
    return re.split(r"[-_]", language or "")[0].lower()


def _lower(word: str, language: str) -> str:
    if language in ("tr", "az"):
        word = word.replace("I", "ı").replace("İ", "i")
    return word.lower()


_UNIT_AFTER_SLASH = re.compile(r"°?[^\W\d_]\w*")


def _char_map(spoken: Traced, length: int) -> list[Optional[int]]:
    """For each character of the written text, its position in the spoken text if the reader kept it."""
    mapping: list[Optional[int]] = [None] * length
    for position, source in enumerate(spoken.origin):
        if source is not None:
            mapping[source] = position
    return mapping


def _surviving_span(mapping: list[Optional[int]], start: int, end: int) -> Optional[tuple[int, int]]:
    """Where ``source[start:end]`` lies in the target, if every character survived in one piece."""
    positions = mapping[start:end]
    if not positions or any(p is None for p in positions):
        return None
    if positions[-1] - positions[0] != end - start - 1:
        return None
    return positions[0], positions[-1] + 1


def _rewrite(reader: Traced, text: str, language: str, caps, slashes, romans=()) -> str:
    """Apply the Roman numeral, case and slash readings to the spoken text, on spans it kept as written."""
    spoken, mapping = reader.text, _char_map(reader, len(text))
    edits: list[tuple[int, int, str]] = []
    read = set()
    for start, end, reading in romans:
        span = _surviving_span(mapping, start, end)
        if span is None:
            continue
        found = roman_words(spoken[span[0] : span[1]], reading, language, spoken[: span[0]], spoken[span[1] :])
        if found is None:
            continue
        words, taken = found
        edits.append((span[0], span[1] + taken, words))
        read.add((start, end))
    for start, end, case in caps:
        if case == "caps" or (start, end) in read:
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


def replace_in_context(
    items: Sequence[tuple[str, Optional[str]]],
    classifier: Any,
) -> list[tuple[str, Optional[str]]]:
    """Each (text, language) with the replacement rules applied (``piper.context_replacer``).

    A rule that always replaces applies as is ("Mr." -> "Mister": the voice otherwise stops after
    the period as at a sentence's end, or draws the word out); the others are decided by the
    classifier's replacement facet ("St. James's" -> "Saint", "Baker St. Then" keeps it). A text
    no rule matches costs no model call.
    """
    analyses = classifier.analyze_many(list(items), ["replacement"])
    out = []
    for (text, language), analysis in zip(items, analyses):
        for start, end, replacement in sorted(analysis.replacements, reverse=True):
            text = text[:start] + replacement + text[end:]
        out.append((text, language))
    return out


def verbalize_in_context(
    items: Sequence[tuple[str, Optional[str]]],
    classifier: Any,
    facets: Sequence[str] = FACETS,
    replacements: bool = True,
) -> list[str]:
    """The spoken text of each (text, language), every facet decided in one classifier batch.

    ``classifier`` is a ``piper.semantic_classifier.SemanticClassifierRunner``: ``analyze_many``
    decides the spans of the written texts; a number the reader only sees after a fixed form
    moved it is classified on the reader's text with ``classify``.
    """
    if replacements:
        items = replace_in_context(items, classifier)
    analyses = classifier.analyze_many(list(items), [facet for facet in facets if facet in FACETS])
    out = []
    for (text, language), analysis in zip(items, analyses):
        base = _base_language(language)
        modes = {(start, end): mode for start, end, mode in analysis.numbers}

        def number_modes(display: str, spans: list[tuple[int, int]], sources) -> list[str]:
            picked: list[Optional[str]] = []
            missing = []
            for (start, end), source in zip(spans, sources):
                mode = modes.get(source)
                if mode is None:
                    missing.append((start, end))
                picked.append(mode)
            if missing:
                labels = iter(classifier.classify([(display, language, [("number", a, b) for a, b in missing])])[0])
                picked = [mode if mode is not None else next(labels) for mode in picked]
            return picked

        spoken = verbalize_spoken_traced(text, base, number_modes) if "number" in facets else Traced(text)
        out.append(_rewrite(spoken, text, base, analysis.caps, analysis.slashes, analysis.romans))
    return out


__all__ = ["FACETS", "PER_WORDS", "replace_in_context", "verbalize_in_context"]
