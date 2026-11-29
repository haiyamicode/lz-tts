"""Roman numerals read in a language, in the reading the semantic classifier picked.

The classifier decides what a numeral is (``roman`` facet): cardinal (World War II), ordinal
(XIXe siècle, das II. Vatikanische Konzil), regnal or regnal_f (after a man's or a woman's name:
Henry VIII, Isabel II) or year (MMXXIV); ``keep`` never reaches here. The language decides the
words: a king is "the eighth" in English, "der Achte" in German, "quatorze" in French (only the
first is "premier"), "trece" past ten in Spanish and Portuguese, "quattordicesimo" in Italian,
"đệ nhị" in Vietnamese up to ten and a cardinal past it, "八世" in Chinese.
"""

from __future__ import annotations

import re
from typing import Optional

from num2words import num2words

from .locales import LOCALES

_VALUES = {"M": 1000, "D": 500, "C": 100, "L": 50, "X": 10, "V": 5, "I": 1}
_NUMERAL_RE = re.compile(r"[MDCLXVImdclxvi]+")

LANGUAGES = frozenset({"de", "en", "es", "fr", "it", "pt", "vi", "zh"})


def roman_value(numeral: str) -> int:
    """The value of a canonical numeral (the classifier's span finder only passes those)."""
    total = 0
    values = [_VALUES[char] for char in numeral.upper()]
    for value, following in zip(values, values[1:] + [0]):
        total += -value if value < following else value
    return total


def _words_before(before: str, count: int) -> list[str]:
    return re.findall(r"\w+", before.lower())[-count:]


def _feminine(words: str) -> str:
    # segundo -> segunda, vigésimo quinto -> vigésima quinta, ventitreesimo -> ventitreesima
    return re.sub(r"o\b", "a", words)


# --------------------------------------------------------------------------- languages


def _en(value: int, reading: str, before: str, after: str) -> str:
    if reading == "cardinal":
        return num2words(value, lang="en")
    if reading == "year":
        return LOCALES["en"].year_words(value)
    words = num2words(value, lang="en", to="ordinal")
    if reading == "ordinal" or re.search(r"\bthe\s*$", before, re.IGNORECASE):
        return words
    return f"the {words}"  # Henry VIII


_SINO = {1: "nhất", 2: "nhị", 3: "tam", 4: "tứ", 5: "ngũ", 6: "lục", 7: "thất", 8: "bát", 9: "cửu", 10: "thập"}


def _vi(value: int, reading: str, before: str, after: str) -> str:
    locale = LOCALES["vi"]
    if reading in ("regnal", "regnal_f"):
        # Elizabeth II is "Elizabeth đệ nhị"; past ten a cardinal: Louis XIV "Louis mười bốn".
        return f"đệ {_SINO[value]}" if value in _SINO else locale.number_words(value)
    if reading == "ordinal" and not re.search(r"thứ\s*$", before, re.IGNORECASE):
        # Thế chiến II is "thế chiến thứ hai", lần thứ I "lần thứ nhất".
        return f"thứ {locale.cardinal_words(value, 'thứ ', after)}"
    return locale.cardinal_words(value, before, after)


def _zh(value: int, reading: str, before: str, after: str) -> str:
    words = LOCALES["zh"].cardinal_words(value, before, after)
    if reading == "ordinal" and not before.rstrip().endswith("第"):
        return f"第{words}"
    if reading in ("regnal", "regnal_f") and not after.lstrip().startswith("世"):
        return f"{words}世"  # 亨利VIII -> 亨利八世
    return words


def _fr(value: int, reading: str, before: str, after: str, suffix: str) -> str:
    if suffix:
        reading = "ordinal"
    first = "première" if reading == "regnal_f" or re.match(r"(?:re|ère|ʳᵉ)s?$", suffix) else "premier"
    if value == 1 and reading != "cardinal" and reading != "year":
        return first + ("s" if suffix.endswith("s") else "")
    if reading == "ordinal":
        return num2words(value, lang="fr", to="ordinal") + ("s" if suffix.endswith("s") else "")
    return LOCALES["fr"].number_words(value)  # Louis XIV is "Louis quatorze"


_DE_ORDINAL_PERIOD_RE = re.compile(r"\.(?=\s*\w)")
_DE_REGNAL_PERIOD_RE = re.compile(r"\.(?=\s*[a-zäöüß]|\s*[,;:])")
_DE_DATIVE = frozenset({"aus", "bei", "mit", "nach", "seit", "von", "zu", "unter", "gegenüber", "vom", "zum"})
_DE_ACCUSATIVE = frozenset({"für", "gegen", "durch", "ohne", "um", "über"})
_DE_CASES = _DE_DATIVE | _DE_ACCUSATIVE


def _de(value: int, reading: str, before: str, after: str) -> tuple[str, int]:
    """The words and how many characters after the numeral they take (the ordinal's period)."""
    locale = LOCALES["de"]
    if reading == "cardinal":
        return locale.number_words(value), 0
    if reading == "year":
        return locale.year_words(value) if locale.year_words else locale.number_words(value), 0
    if reading == "ordinal":
        # das II. Vatikanische Konzil, im XX. Jahrhundert: an adjective, like 20. with its period.
        period = _DE_ORDINAL_PERIOD_RE.match(after)
        return locale.ordinal_words(value, before, after[1:] if period else after), 1 if period else 0
    # Ludwig XIV. -> Ludwig der Vierzehnte; unter Ludwig XIV. -> unter Ludwig dem Vierzehnten.
    stem = num2words(value, lang="de", to="ordinal")
    stem = stem[0].upper() + stem[1:]
    names = re.findall(r"\w+", before)
    index = len(names)
    # Walk back over the name (Johannes Paul) to the word governing its case; a preposition
    # starting the sentence is capitalized too (Unter Ludwig XIV.).
    while index and names[index - 1][:1].isupper() and names[index - 1].lower() not in _DE_CASES:
        index -= 1
    governing = names[index - 1].lower() if index else ""
    feminine = reading == "regnal_f"
    if governing in _DE_DATIVE:
        words = f"der {stem}n" if feminine else f"dem {stem}n"
    elif governing in _DE_ACCUSATIVE:
        words = f"die {stem}" if feminine else f"den {stem}n"
    else:
        words = f"die {stem}" if feminine else f"der {stem}"
    # The period goes with the numeral before a lower-case word or a comma; before a capital it
    # may end the sentence, so it stays.
    return words, 1 if _DE_REGNAL_PERIOD_RE.match(after) else 0


_ARTICLES = {
    "es": (frozenset({"el", "del", "al", "un", "este", "ese", "aquel", "su", "nuestro"}),
           frozenset({"la", "una", "esta", "esa", "aquella"})),
    "pt": (frozenset({"o", "do", "ao", "no", "pelo", "um", "este", "esse", "seu", "nosso"}),
           frozenset({"a", "da", "à", "na", "pela", "uma", "esta", "essa", "sua", "nossa"})),
    "it": (frozenset({"il", "lo", "del", "dello", "al", "nel", "sul", "un", "questo", "quel"}),
           frozenset({"la", "della", "alla", "nella", "sulla", "una", "questa", "quella"})),
}


def _romance(language: str, value: int, reading: str, before: str, after: str) -> str:
    locale = LOCALES[language]
    if reading in ("cardinal", "year"):
        return locale.number_words(value)
    masculine, feminine = _ARTICLES[language]
    previous = (_words_before(before, 1) or [""])[0]
    if reading == "ordinal":
        # la II Guerra Mondiale -> la seconda guerra mondiale; el III Congreso -> el tercer congreso
        words = num2words(value, lang=language, to="ordinal")
        if previous in feminine:
            return _feminine(words)
        if language == "es" and previous in masculine and re.match(r"\s+\w", after):
            words = re.sub(r"^(prim|terc)ero\b", r"\1er", words)
        return words
    if language != "it" and value > 10:
        return locale.number_words(value)  # Alfonso XIII "trece", Bento XVI "dezesseis"
    words = num2words(value, lang=language, to="ordinal")
    return _feminine(words) if reading == "regnal_f" else words


def roman_words(written: str, reading: str, language: str, before: str, after: str) -> Optional[tuple[str, int]]:
    """The words for a numeral span (``written``: as the span finder found it, a French ending or
    the parentheses' content included) and how many characters of ``after`` they replace too;
    None when the language has no reading (the numeral stays)."""
    if reading == "keep" or language not in LANGUAGES:
        return None
    numeral = _NUMERAL_RE.match(written).group(0)
    suffix = written[len(numeral) :]
    if suffix and language != "fr":
        return None
    value = roman_value(numeral)
    if language == "de":
        return _de(value, reading, before, after)
    if language == "fr":
        return _fr(value, reading, before, after, suffix), 0
    if language == "en":
        return _en(value, reading, before, after), 0
    if language == "vi":
        return _vi(value, reading, before, after), 0
    if language == "zh":
        return _zh(value, reading, before, after), 0
    return _romance(language, value, reading, before, after), 0


__all__ = ["LANGUAGES", "roman_value", "roman_words"]
