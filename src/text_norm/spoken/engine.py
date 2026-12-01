"""Language-aware written-form verbalization for raw-text TTS frontends."""

from __future__ import annotations

import re
import unicodedata
from typing import Callable, Optional

from .rules import RuleContext, apply_language_rules
from .locales.base import context
from .traced import Traced

from .locales import (
    ALL_DAY_WORDS as _ALL_DAY_WORDS,
    BASE_LANGUAGE_ALIASES as _BASE_LANGUAGE_ALIASES,
    CARBON_DIOXIDE_WORDS as _CARBON_DIOXIDE_WORDS,
    CURRENCY_ALIAS_WORDS as _CURRENCY_ALIAS_WORDS,
    CURRENCY_ATTRIBUTIVE_NOUNS as _CURRENCY_ATTRIBUTIVE_NOUNS,
    CURRENCY_FEMININE_ONE as _CURRENCY_FEMININE_ONE,
    CURRENCY_MAGNITUDES as _CURRENCY_MAGNITUDES,
    CURRENCY_SINGULAR_WORDS as _CURRENCY_SINGULAR_WORDS,
    CURRENCY_WORDS as _CURRENCY_WORDS,
    DECIMAL_WORDS as _DECIMAL_WORDS,
    FEMININE_ONE_WORD as _FEMININE_ONE_WORD,
    GROUPING_SEPARATOR as _GROUPING_SEPARATOR,
    LOCALES as _LOCALES,
    PERCENT_WORDS as _PERCENT_WORDS,
    RATE_DENOMINATOR_ALIASES as _RATE_DENOMINATOR_ALIASES,
    RATE_DENOMINATOR_WORDS as _RATE_DENOMINATOR_WORDS,
    RATE_TEMPLATES as _RATE_TEMPLATES,
    RANGE_WORDS as _RANGE_WORDS,
    ROUND_THE_CLOCK_WORDS as _ROUND_THE_CLOCK_WORDS,
    SUPPORTED_LANGUAGES as _SUPPORTED_LANGUAGES,
    TECH_LETTER_WORDS as _TECH_LETTER_WORDS,
    UNIT_ALIASES as _UNIT_ALIASES,
    UNIT_FEMININE_ONE as _UNIT_FEMININE_ONE,
    UNIT_SINGULAR_WORDS as _UNIT_SINGULAR_WORDS,
    UNIT_WORDS as _UNIT_WORDS,
)

_CJK_SCRIPT = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
_TOKEN_LEFT_BOUNDARY = rf"(?:(?<![\w/])|(?<=[{_CJK_SCRIPT}]))"
_TOKEN_RIGHT_BOUNDARY = rf"(?:(?![\w/])|(?=[{_CJK_SCRIPT}]))"
_ROUND_THE_CLOCK_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}24\s*/\s*7{_TOKEN_RIGHT_BOUNDARY}"
)


def _alias_pattern(aliases: tuple[str, ...]) -> str:
    return "|".join(
        re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)
    )


def _all_day_pattern(language: str) -> re.Pattern[str]:
    word_aliases = _alias_pattern(_LOCALES[language].all_day_hour_aliases)
    hour_token = rf"h|{word_aliases}" if word_aliases else "h"
    return re.compile(
        rf"{_TOKEN_LEFT_BOUNDARY}24\s*(?:{hour_token})?\s*/\s*24"
        rf"{_TOKEN_RIGHT_BOUNDARY}",
        re.IGNORECASE,
    )


_ALL_DAY_RES = {
    language: _all_day_pattern(language) for language in _SUPPORTED_LANGUAGES
}
_CARBON_DIOXIDE_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}CO[₂2]{_TOKEN_RIGHT_BOUNDARY}"
)
_COMPACT_TECH_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?P<number>\d+)"
    rf"(?P<letter>[KDG]){_TOKEN_RIGHT_BOUNDARY}"
)
# A spaced em dash is a break between clauses (Chapter 21 — 1999), never a range.
_RANGE_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?P<start>[-−]?\d{{1,4}})(?:\s*[-–]\s*|—)"
    rf"(?P<end>[-−]?\d{{1,4}}){_TOKEN_RIGHT_BOUNDARY}"
)


def _clock_pattern(language: str) -> re.Pattern[str]:
    locale = _LOCALES[language]
    suffix_aliases = _alias_pattern(locale.clock_suffix_aliases)
    suffix = rf"(?:\s*(?:{suffix_aliases}))?" if suffix_aliases else ""
    meridiem = r"(?:\s*(?P<meridiem>[ap]\.?\s*m\.?))?"
    return re.compile(
        rf"{_TOKEN_LEFT_BOUNDARY}(?P<hour>[01]?\d|2[0-3])\s*"
        r"(?P<separator>:|h)\s*"
        r"(?P<minute>[0-5]\d)"
        rf"{meridiem}{suffix}{_TOKEN_RIGHT_BOUNDARY}",
        re.IGNORECASE,
    )


_CLOCK_RES = {
    language: _clock_pattern(language) for language in _SUPPORTED_LANGUAGES
}
_BARE_HOUR_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?P<hour>\d{{1,3}})\s*h{_TOKEN_RIGHT_BOUNDARY}",
    re.IGNORECASE,
)
_NUMERIC_TOKEN = r"[-−]?\d+(?:(?:[.,])\d+)*"
_COMMON_MEASUREMENT_UNIT_ALIASES = {
    "km": "km",
    "mi": "mi",
    "m": "m",
    "cm": "cm",
    "mm": "mm",
    "kg": "kg",
    "g": "g",
    "mg": "mg",
    "m²": "m²",
    "cm²": "cm²",
    "km²": "km²",
    "m³": "m³",
    "cm³": "cm³",
    "ha": "ha",
    "l": "l",
    "ℓ": "l",
    "ml": "ml",
    "mah": "mah",
    "kwh": "kwh",
    "ghz": "ghz",
    "mhz": "mhz",
    "lb": "lb",
    "lbs": "lb",
    "oz": "oz",
    "fl oz": "fl oz",
    "fl. oz.": "fl oz",
    "fl. oz": "fl oz",
    "ft": "ft",
    "yd": "yd",
    "yds": "yd",
    "gal": "gal",
    "ft²": "ft²",
    "sq ft": "ft²",
    "sq. ft.": "ft²",
    "sq. ft": "ft²",
    "sqft": "ft²",
    "psi": "psi",
    "℉": "°f",
    "mph": "mph",
    "kph": "kph",
    "mpg": "mpg",
    "hr": "hr",
    "hrs": "hr",
    "min": "min",
    "mins": "min",
    "sec": "sec",
    "secs": "sec",
}
# Units read as a rate of two others: 60 mph is sixty miles per hour, in each language's rate grammar.
_COMPOUND_UNITS = {"mph": ("mi", "h"), "kph": ("km", "h"), "mpg": ("mi", "gal")}
# Only as written: 5 W but not "5 w", 16 GB but not "16 gb"; m2 but not the M2 chip.
_CASE_SENSITIVE_MEASUREMENT_UNIT_ALIASES = {
    "W": "w",
    "kW": "kw",
    "GB": "gb",
    "MB": "mb",
    "TB": "tb",
    "MP": "mp",
    "°C": "°c",
    "°F": "°f",
    "ft2": "ft²",
    "m2": "m²",
    "cm2": "cm²",
    "km2": "km²",
    "m3": "m³",
    "cm3": "cm³",
}
_CASE_SENSITIVE_MEASUREMENT_UNIT_CASEFOLDS = frozenset(
    alias.casefold() for alias in _CASE_SENSITIVE_MEASUREMENT_UNIT_ALIASES
)
_COMMON_RATE_DENOMINATOR_ALIASES = {
    "h": "h",
    "s": "s",
    "min": "min",
    "d": "d",
}
_ALL_MEASUREMENT_UNIT_ALIASES = frozenset(
    _COMMON_MEASUREMENT_UNIT_ALIASES
).union(
    _CASE_SENSITIVE_MEASUREMENT_UNIT_ALIASES
).union(
    alias for aliases in _UNIT_ALIASES.values() for alias in aliases
)
_ALL_RATE_DENOMINATOR_ALIASES = frozenset(
    _COMMON_RATE_DENOMINATOR_ALIASES
).union(
    alias
    for aliases in _RATE_DENOMINATOR_ALIASES.values()
    for alias in aliases
)
_MEASUREMENT_UNIT_TOKEN = "|".join(
    re.escape(alias)
    for alias in sorted(_ALL_MEASUREMENT_UNIT_ALIASES, key=len, reverse=True)
)
_RATE_DENOMINATOR_TOKEN = "|".join(
    re.escape(alias)
    for alias in sorted(_ALL_RATE_DENOMINATOR_ALIASES, key=len, reverse=True)
)
_RATE_UNIT_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?P<number>{_NUMERIC_TOKEN})\s*"
    rf"(?P<numerator>{_MEASUREMENT_UNIT_TOKEN})\s*/\s*"
    rf"(?P<denominator>{_RATE_DENOMINATOR_TOKEN})"
    rf"{_TOKEN_RIGHT_BOUNDARY}",
    re.IGNORECASE,
)
_CURRENCY_MAGNITUDE_TOKEN = "|".join(
    re.escape(magnitude)
    for magnitude in sorted(
        {
            magnitude
            for magnitudes in _CURRENCY_MAGNITUDES.values()
            for magnitude in magnitudes
        },
        key=len,
        reverse=True,
    )
)
_CURRENCY_ALIASES = {
    "US$": "USD",
    "R$": "BRL",
    "C$": "CAD",
    "A$": "AUD",
    "CN¥": "CNY",
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "₩": "KRW",
    "₫": "VND",
    "đ": "VND",
    "Đ": "VND",
    "₹": "INR",
    "USD": "USD",
    "EUR": "EUR",
    "GBP": "GBP",
    "JPY": "JPY",
    "KRW": "KRW",
    "VND": "VND",
    "BRL": "BRL",
    "CNY": "CNY",
    "RMB": "CNY",
    "INR": "INR",
    "CHF": "CHF",
    "CAD": "CAD",
    "AUD": "AUD",
}
_CURRENCY_TOKEN = "|".join(
    re.escape(alias)
    for alias in sorted(_CURRENCY_ALIASES, key=len, reverse=True)
)
_CURRENCY_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?:"
    rf"(?P<prefix>{_CURRENCY_TOKEN})\s*(?P<prefix_number>{_NUMERIC_TOKEN})"
    rf"(?:(?P<prefix_magnitude_separator>\s+|[-‐‑‒–—])"
    rf"(?P<prefix_magnitude>{_CURRENCY_MAGNITUDE_TOKEN}))?"
    rf"|"
    rf"(?P<suffix_number>{_NUMERIC_TOKEN})"
    rf"(?:\s+(?P<suffix_magnitude>{_CURRENCY_MAGNITUDE_TOKEN}))?"
    rf"\s*(?P<suffix>{_CURRENCY_TOKEN})"
    # A slash before a word is a rate ($5/month, 9 Euro/Tag), read by the slash facet.
    rf")(?:{_TOKEN_RIGHT_BOUNDARY}|(?=/[^\W\d_]))",
    re.IGNORECASE,
)
# 5%/năm, 4 GB/tháng: the percent or unit is read, the slash left to the slash facet.
_SLASH_WORD_AHEAD = r"(?=/[^\W\d_])"
_PERCENT_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?P<number>{_NUMERIC_TOKEN})\s*%"
    rf"(?:{_TOKEN_RIGHT_BOUNDARY}|{_SLASH_WORD_AHEAD})"
)
_UNIT_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?P<number>{_NUMERIC_TOKEN})\s*"
    rf"(?P<unit>{_MEASUREMENT_UNIT_TOKEN})"
    rf"(?:{_TOKEN_RIGHT_BOUNDARY}|{_SLASH_WORD_AHEAD})",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}{_NUMERIC_TOKEN}{_TOKEN_RIGHT_BOUNDARY}"
)
# A unit symbol with no number (giá theo kg, price per kg, kg/cm2): only symbols nothing else
# is written as; single letters, all-caps (MB Bank, the M2 chip) and "mm" (a hum) stay.
_BARE_UNIT_RE = re.compile(
    rf"(?:(?<![\w/])|(?<=\w/)|(?<=[{_CJK_SCRIPT}]))"
    r"(?P<unit>kWh|kwh|mAh|GHz|ghz|MHz|mhz|°C|°F|℉|cm²|km²|cm³|cm2|km2|cm3|m²|m³|m2|m3|Kg|kg|Km|km|cm|mg|mL|ml"
    r"|MPH|mph|kph|mpg|lbs|lb|fl oz|oz|sq ft|sqft|ft²|yds|yd|psi)"
    rf"(?:{_TOKEN_RIGHT_BOUNDARY}|{_SLASH_WORD_AHEAD})"
)
# "in" is a preposition unless nothing it could govern follows (12 in., 12 in x 8 in) or it ends a
# height in feet (6 ft 2 in tall); "5 in a row" and "3 in 10" stay.
_INCH_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?:(?P<feet>{_NUMERIC_TOKEN})\s*(?:ft|feet|foot)\.?\s+)?"
    rf"(?P<number>{_NUMERIC_TOKEN})\s*in(?![\w-])"
)
_INCH_FOLLOWS_RE = re.compile(r"\s*(?:$|[^\w\s-]|[x×]\s*\d)")
# Words after which a bare unit means one of it: "per kg", "by the kg", "/kg".
_ONE_UNIT_BEFORE = {
    "en": ("per", "a", "an", "each", "every", "the"),
    "de": ("pro", "je", "ein", "eine", "die"),
    "es": ("por", "el", "un", "una", "cada"),
    "fr": ("par", "le", "la", "un", "une", "chaque", "au"),
    "it": ("al", "per", "il", "un", "una", "ogni"),
    "pt": ("por", "o", "um", "uma", "cada", "ao"),
}

_OPAQUE_SPAN_RE = re.compile(
    r"https?://\S+"
    r"|www\.\S+"
    r"|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
    rf"|{_TOKEN_LEFT_BOUNDARY}(?:[A-Za-z]:)?"
    rf"(?:[/\\][^\s/\\]+){{2,}}{_TOKEN_RIGHT_BOUNDARY}",
    re.IGNORECASE,
)
_MACHINE_NUMERIC_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}(?=[A-Za-z0-9_.-]*\d)"
    rf"[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z0-9_.-]+"
    rf"{_TOKEN_RIGHT_BOUNDARY}"
    rf"|{_TOKEN_LEFT_BOUNDARY}\d+(?:\.\d+)+"
    rf"(?:[-_]?(?:alpha|beta|dev|pre|rc)\d*)"
    rf"{_TOKEN_RIGHT_BOUNDARY}"
    rf"|{_TOKEN_LEFT_BOUNDARY}(?:\d{{1,3}}\.){{3}}\d{{1,3}}"
    rf"{_TOKEN_RIGHT_BOUNDARY}",
    re.IGNORECASE,
)
# Only digits and number signs are folded to ASCII when numbers are read by
# mode: the text's own punctuation (，。！) stays for the model.
_FULLWIDTH_NUMERIC_RE = re.compile(r"[\uff04\uff05\uff0b\uff0d\uff0e\uff0f\uff10-\uff19]")
_DIGIT_RUN_RE = re.compile(r"\d+")
_DASH_RE = re.compile(r"\s*[-‐‑‒–—]\s*")
_ORDINAL_PERIOD_RE = re.compile(r"\.(?P<space>\s*)(?=\w)")
_UNSPACED_LANGUAGES = frozenset({"ja", "zh"})

NUMBER_MODES = ("cardinal", "year", "ordinal", "digits")
# (text, number spans) -> one of NUMBER_MODES per span.
# (text, number spans, where each span came from in the source text if it was carried over whole) -> modes.
NumberModes = Callable[[str, list[tuple[int, int]], list[Optional[tuple[int, int]]]], list[str]]
_AMBIGUOUS_NUMERIC_RE = re.compile(
    rf"{_TOKEN_LEFT_BOUNDARY}\d+(?:\.\d+){{2,}}{_TOKEN_RIGHT_BOUNDARY}"
    rf"|{_TOKEN_LEFT_BOUNDARY}\d{{1,4}}[/-]\d{{1,2}}"
    rf"[/-]\d{{1,4}}{_TOKEN_RIGHT_BOUNDARY}"
    rf"|{_TOKEN_LEFT_BOUNDARY}\+?\(?\d{{1,4}}\)?"
    rf"(?:[\t \-‐‑‒–—]\d{{2,5}}){{2,}}{_TOKEN_RIGHT_BOUNDARY}"
    rf"|{_TOKEN_LEFT_BOUNDARY}\d{{2,}}"
    rf"(?:[\-‐‑‒–—]\d{{2,}})+{_TOKEN_RIGHT_BOUNDARY}",
    re.IGNORECASE,
)


def _base_language(language: str) -> str:
    base = (language or "").strip().lower().replace("_", "-").split("-", 1)[0]
    return _BASE_LANGUAGE_ALIASES.get(base, base)


def _number_words(value: int, language: str) -> str:
    return _LOCALES[language].number_words(value)


def _digit_words(digits: str, language: str, *, fraction: bool = False) -> str:
    locale = _LOCALES[language]
    zero = locale.code_zero_word if not fraction else None
    words = [
        zero if digit == "0" and zero else _number_words(int(digit), language)
        for digit in digits
    ]
    return locale.digit_separator.join(words)


def _fraction_words(fraction: str, language: str) -> str:
    rest = fraction.lstrip("0")
    if (
        not _LOCALES[language].decimal_fraction_number
        or len(fraction) > 3
        or not rest
    ):
        return _digit_words(fraction, language, fraction=True)
    words = _number_words(int(rest), language)
    if rest == fraction:
        return words
    zeros = _digit_words(fraction[: len(fraction) - len(rest)], language, fraction=True)
    return f"{zeros}{_LOCALES[language].digit_separator}{words}"


def _parse_number(raw: str, language: str) -> tuple[int, str | None] | None:
    sign = -1 if raw.startswith(("-", "−")) else 1
    if sign < 0:
        raw = raw[1:]
    separators = [char for char in raw if char in ".,"]
    if not separators:
        return sign * int(raw), None

    groups = re.split(r"[.,]", raw)
    if any(not group for group in groups):
        return None

    unique_separators = set(separators)
    if len(unique_separators) == 1 and len(groups) > 2:
        if len(groups[0]) <= 3 and all(
            len(group) == 3 for group in groups[1:]
        ):
            return sign * int("".join(groups)), None
        return None

    if len(unique_separators) == 2:
        decimal_index = max(raw.rfind("."), raw.rfind(","))
        integer_raw = re.sub(r"[.,]", "", raw[:decimal_index])
        fraction = raw[decimal_index + 1 :]
        if not integer_raw or not fraction:
            return None
        return sign * int(integer_raw), fraction

    separator = separators[0]
    integer_raw, fraction = groups
    if (
        separator == _GROUPING_SEPARATOR[language]
        and len(fraction) == 3
        and len(integer_raw) <= 3
    ):
        return sign * int(integer_raw + fraction), None
    return sign * int(integer_raw), fraction


def _spoken_number(raw: str, language: str) -> str:
    try:
        negative = raw.startswith(("-", "−"))
        unsigned = raw[1:] if negative else raw
        if unsigned.isdigit() and len(unsigned) > 1 and unsigned.startswith("0"):
            result = _digit_words(unsigned, language)
            return (
                _LOCALES[language].negative_template.format(number=result)
                if negative
                else result
            )
        parsed = _parse_number(raw, language)
        if parsed is None:
            return raw
        integer, fraction = parsed
        if fraction is not None:
            integer_words = _number_words(abs(integer), language)
        else:
            result = _number_words(abs(integer), language)
            return (
                _LOCALES[language].negative_template.format(number=result)
                if negative
                else result
            )

        result = _LOCALES[language].decimal_template.format(
            integer=integer_words,
            decimal=_DECIMAL_WORDS[language],
            fraction=_fraction_words(fraction, language),
        )
        return (
            _LOCALES[language].negative_template.format(number=result)
            if negative
            else result
        )
    except (ArithmeticError, KeyError, NotImplementedError, OverflowError, ValueError):
        return raw


def _is_one(raw: str, language: str) -> bool:
    parsed = _parse_number(raw, language)
    if parsed is None:
        return False
    integer, fraction = parsed
    return integer == 1 and (
        fraction is None or all(digit == "0" for digit in fraction)
    )


def _quantity_words(raw: str, language: str) -> str:
    one_quantity_word = _LOCALES[language].one_quantity_word
    if _is_one(raw, language) and one_quantity_word is not None:
        return one_quantity_word
    return _spoken_number(raw, language)


def _join_quantity_unit(quantity: str, unit: str, language: str) -> str:
    separator = _LOCALES[language].quantity_unit_separator
    return f"{quantity}{separator}{unit}"


def _canonical_currency(raw: str) -> str:
    canonical = _CURRENCY_ALIASES.get(raw)
    if canonical is None:
        canonical = _CURRENCY_ALIASES[raw.upper()]
    return canonical


def _currency_quantity_words(raw: str, language: str) -> str:
    parsed = _parse_number(raw, language)
    if parsed is not None:
        integer, fraction = parsed
        if fraction is not None and all(digit == "0" for digit in fraction):
            return _number_words(integer, language)
    return _quantity_words(raw, language)


def _currency_words(
    raw: str,
    currency: str,
    language: str,
    magnitude: str | None = None,
    *,
    attributive: bool = False,
    unit_override: str | None = None,
) -> str:
    unit = unit_override or _CURRENCY_WORDS[language][currency]
    if (magnitude is None and _is_one(raw, language)) or attributive:
        unit = _CURRENCY_SINGULAR_WORDS.get(language, {}).get(currency, unit)

    quantity = _currency_quantity_words(raw, language)
    if magnitude is None:
        if (
            _is_one(raw, language)
            and currency in _CURRENCY_FEMININE_ONE.get(language, set())
        ):
            quantity = _FEMININE_ONE_WORD[language]
        return _join_quantity_unit(quantity, unit, language)

    magnitude_entry = _CURRENCY_MAGNITUDES.get(language, {}).get(
        magnitude.casefold()
    )
    if magnitude_entry is None:
        raise ValueError(
            f"Unsupported currency magnitude {magnitude!r} for {language}"
        )
    magnitude_words, connector = magnitude_entry
    magnitude_one_words = _LOCALES[language].currency_magnitude_one_words
    if _is_one(raw, language) and magnitude.casefold() in magnitude_one_words:
        amount = magnitude_one_words[magnitude.casefold()]
    else:
        amount = f"{quantity} {magnitude_words}"

    if connector:
        elision_vowels = _LOCALES[language].currency_connector_elision_vowels
        if elision_vowels and unit[0].lower() in elision_vowels:
            return f"{amount} d'{unit}"
        return f"{amount} {connector} {unit}"
    return f"{amount} {unit}"


def _currency_match_words(match: re.Match[str], language: str) -> str:
    raw = match.group("prefix_number") or match.group("suffix_number")
    token = match.group("prefix") or match.group("suffix")
    magnitude = match.group("prefix_magnitude") or match.group(
        "suffix_magnitude"
    )
    magnitude_separator = match.group("prefix_magnitude_separator")
    attributive = bool(
        magnitude_separator and not magnitude_separator.isspace()
    )
    if (
        match.group("prefix")
        and magnitude is not None
        and not attributive
    ):
        following_word = re.match(
            r"\s+(?P<word>[A-Za-z]+)",
            match.string[match.end() :],
        )
        attributive = bool(
            following_word
            and following_word.group("word").lower()
            in _CURRENCY_ATTRIBUTIVE_NOUNS.get(language, frozenset())
        )
    if (
        magnitude is not None
        and magnitude.casefold() not in _CURRENCY_MAGNITUDES.get(language, {})
    ):
        return match.group(0)
    return _currency_words(
        raw,
        _canonical_currency(token),
        language,
        magnitude,
        attributive=attributive,
        unit_override=_CURRENCY_ALIAS_WORDS.get(language, {}).get(token),
    )


def _denominator_word(key: str, language: str) -> str:
    return _RATE_DENOMINATOR_WORDS[language].get(key) or _UNIT_SINGULAR_WORDS.get(language, {}).get(
        key, _UNIT_WORDS[language][key]
    )


def _compound_words(raw: str | None, unit_key: str, language: str) -> str:
    """mph and the like through the language's rate template; no number = the unit alone."""
    numerator_key, denominator_key = _COMPOUND_UNITS[unit_key]
    numerator = _UNIT_WORDS[language][numerator_key]
    if raw is not None and _is_one(raw, language):
        numerator = _UNIT_SINGULAR_WORDS.get(language, {}).get(numerator_key, numerator)
    quantity = "" if raw is None else _unit_quantity_words(raw, numerator_key, language)
    words = _RATE_TEMPLATES[language].format(
        quantity=quantity, numerator=numerator, denominator=_denominator_word(denominator_key, language)
    )
    return re.sub(r"\s+", " ", words).strip()


def _unit_words(raw: str, unit_key: str, language: str) -> str:
    if unit_key in _COMPOUND_UNITS:
        return _compound_words(raw, unit_key, language)
    unit = _UNIT_WORDS[language][unit_key]
    if _is_one(raw, language):
        unit = _UNIT_SINGULAR_WORDS.get(language, {}).get(unit_key, unit)
    return _join_quantity_unit(
        _unit_quantity_words(raw, unit_key, language),
        unit,
        language,
    )


def unit_word(token: str, language: str) -> str | None:
    """A unit abbreviation read as one of it (the kg of "per kg": kilogram; the h of km/h: hour), else None."""
    if language not in _UNIT_WORDS:
        return None
    unit_key = _canonical_measurement_unit(token, language)
    if unit_key in _COMPOUND_UNITS:
        return _compound_words(None, unit_key, language)
    if unit_key is not None and unit_key in _UNIT_WORDS[language]:
        return _UNIT_SINGULAR_WORDS.get(language, {}).get(unit_key, _UNIT_WORDS[language][unit_key])
    denominator = _COMMON_RATE_DENOMINATOR_ALIASES.get(token) or _RATE_DENOMINATOR_ALIASES[language].get(token)
    return _RATE_DENOMINATOR_WORDS[language].get(denominator) if denominator else None


def _bare_unit_words(match: re.Match[str], language: str) -> str:
    unit_key = _canonical_measurement_unit(match.group("unit"), language)
    if unit_key in _COMPOUND_UNITS:
        return _compound_words(None, unit_key, language)
    if unit_key is None or unit_key not in _UNIT_WORDS[language]:
        return match.group(0)
    before, _ = context(match.string, match.start(), match.end())
    previous = re.search(r"(\w+)\s*$", before)
    if before.endswith("/") or (
        previous is not None and previous.group(1).casefold() in _ONE_UNIT_BEFORE.get(language, ())
    ):
        return unit_word(match.group("unit"), language) or match.group(0)
    return _UNIT_WORDS[language][unit_key]


def _unit_quantity_words(raw: str, unit_key: str, language: str) -> str:
    if (
        _is_one(raw, language)
        and unit_key in _UNIT_FEMININE_ONE.get(language, frozenset())
    ):
        return _FEMININE_ONE_WORD[language]
    cardinal_words = _LOCALES[language].cardinal_words
    parsed = _parse_number(raw, language) if cardinal_words is not None else None
    if parsed is not None and parsed[1] is None and parsed[0] >= 0 and not (len(raw) > 1 and raw.startswith("0")):
        # The numeral a counter takes: 两公里, 두 시간.
        if not (_is_one(raw, language) and _LOCALES[language].one_quantity_word is not None):
            return cardinal_words(parsed[0], "", " " + _UNIT_WORDS[language][unit_key])
    return _quantity_words(raw, language)


def _canonical_measurement_unit(raw: str, language: str) -> str | None:
    if raw == "M":
        return None
    case_sensitive = _CASE_SENSITIVE_MEASUREMENT_UNIT_ALIASES.get(raw)
    if case_sensitive is not None:
        return case_sensitive
    normalized = raw.casefold()
    if normalized in _CASE_SENSITIVE_MEASUREMENT_UNIT_CASEFOLDS:
        return None
    return _COMMON_MEASUREMENT_UNIT_ALIASES.get(
        normalized
    ) or _UNIT_ALIASES[language].get(normalized)


def _unit_match_words(match: re.Match[str], language: str) -> str:
    unit_key = _canonical_measurement_unit(match.group("unit"), language)
    if unit_key is None:
        return match.group(0)
    if _UNIT_ALIASES[language].get(match.group("unit").casefold()) == unit_key and not (
        match.group("unit").casefold() in _COMMON_MEASUREMENT_UNIT_ALIASES
    ):
        # Written as a word (a 10 foot pole, 1 kilometres): only the number is read.
        return _join_quantity_unit(
            _unit_quantity_words(match.group("number"), unit_key, language), match.group("unit"), language
        )
    words = _unit_words(match.group("number"), unit_key, language)
    # sq. ft. takes its last dot; a sentence that ended on it gets it back.
    if match.group("unit").endswith(".") and re.match(r"\s*(?:$|[A-ZÀ-Ý\"'”’)])", match.string[match.end():]):
        words += "."
    return words


def _inch_match_words(match: re.Match[str], language: str) -> str:
    feet = match.group("feet")
    if feet is None and not _INCH_FOLLOWS_RE.match(match.string, match.end()):
        return match.group(0)
    inches = _unit_words(match.group("number"), "in", language)
    if feet is None:
        return inches
    return f"{_unit_words(feet, 'ft', language)} {inches}"


def _rate_match_words(match: re.Match[str], language: str) -> str:
    numerator_key = _canonical_measurement_unit(
        match.group("numerator"),
        language,
    )
    normalized_denominator = match.group("denominator").casefold()
    denominator_key = _COMMON_RATE_DENOMINATOR_ALIASES.get(
        normalized_denominator
    ) or _RATE_DENOMINATOR_ALIASES[language].get(
        normalized_denominator
    )
    if numerator_key not in _UNIT_WORDS[language] or denominator_key is None:
        return match.group(0)

    numerator = _UNIT_WORDS[language][numerator_key]
    if _is_one(match.group("number"), language):
        numerator = _UNIT_SINGULAR_WORDS.get(language, {}).get(
            numerator_key,
            numerator,
        )
    return _RATE_TEMPLATES[language].format(
        quantity=_unit_quantity_words(
            match.group("number"),
            numerator_key,
            language,
        ),
        numerator=numerator,
        denominator=_RATE_DENOMINATOR_WORDS[language][denominator_key],
    )


def _compact_tech_words(raw: str, letter: str, language: str) -> str:
    return _join_quantity_unit(
        _spoken_number(raw, language),
        _TECH_LETTER_WORDS[language][letter],
        language,
    )


def _clock_words(
    hour: int,
    minute: int | None,
    meridiem: str | None,
    language: str,
) -> str:
    return _LOCALES[language].clock_words(hour, minute, meridiem)


def _clock_match_words(match: re.Match[str], language: str) -> str:
    meridiem = match.groupdict().get("meridiem")
    locale = _LOCALES[language]
    spoken = _clock_words(
        int(match.group("hour")),
        int(match.group("minute")),
        meridiem if locale.clock_consumes_meridiem else None,
        language,
    )
    if meridiem and not locale.clock_consumes_meridiem:
        return f"{spoken} {meridiem}"
    return spoken


def _placeholder_name(index: int) -> str:
    name = ""
    value = index
    while True:
        name = chr(ord("A") + value % 26) + name
        value = value // 26 - 1
        if value < 0:
            return f"\ue000{name}\ue001"


def _store_protected(value: str, protected: dict[str, str]) -> str:
    placeholder = _placeholder_name(len(protected))
    protected[placeholder] = value
    return placeholder


def _protect_if_unchanged(
    match: re.Match[str],
    replacement: str,
    protected: dict[str, str],
) -> str:
    if replacement == match.group(0):
        return _store_protected(match.group(0), protected)
    return replacement


def _protect_spans(
    text: Traced,
    pattern: re.Pattern[str],
    protected: dict[str, str],
    *,
    allow_grouped_number: bool = True,
) -> Traced:
    def replace(match: re.Match[str]) -> str:
        value = match.group(0)
        if allow_grouped_number and re.fullmatch(r"\d+(?:\.\d+){2,}", value):
            groups = value.split(".")
            if len(groups[0]) <= 3 and all(
                len(group) == 3 for group in groups[1:]
            ):
                return value
        return _store_protected(value, protected)

    return text.sub(pattern, replace)


def _mark_new_spans(
    protected: dict[str, str],
    deferred: dict[str, str],
    start: int,
    kind: str,
) -> None:
    for index in range(start, len(protected)):
        deferred.setdefault(_placeholder_name(index), kind)


def _mode_words(
    value: int,
    mode: str,
    language: str,
    before: str,
    after: str,
) -> str:
    locale = _LOCALES[language]
    if mode == "year" and locale.year_words is not None and value < 10000:
        return locale.year_words(value)
    if mode == "ordinal" and locale.ordinal_words is not None:
        return locale.ordinal_words(value, before, after)
    if locale.cardinal_words is not None:
        return locale.cardinal_words(value, before, after)
    return locale.number_words(value)


def _number_mode_words(
    digits: str,
    mode: str,
    language: str,
    before: str,
    after: str,
) -> str:
    if mode == "digits":
        return _digit_words(digits, language)
    rest = digits.lstrip("0")
    if mode == "cardinal" and digits.startswith("0") and len(digits) > 1:
        # Zeros are spoken before a cardinal: 06 → zéro six (French phone pairs).
        zeros = _digit_words(digits[: len(digits) - len(rest)], language)
        if not rest:
            return zeros
        joiner = "" if language in _UNSPACED_LANGUAGES else " "
        return zeros + joiner + _mode_words(int(rest), mode, language, before, after)
    return _mode_words(int(digits), mode, language, before, after)


def _group_span_words(
    span: str,
    modes: list[str],
    language: str,
    before: str,
    after: str,
) -> str:
    """Read a range, date, phone number or other digit groups by mode."""
    groups = list(_DIGIT_RUN_RE.finditer(span))
    unspaced = language in _UNSPACED_LANGUAGES
    words = [
        _number_mode_words(group.group(0), mode, language, before, after)
        for group, mode in zip(groups, modes)
    ]
    separators = [
        span[left.end() : right.start()] for left, right in zip(groups, groups[1:])
    ]
    if (
        len(groups) == 2
        and modes[0] != "digits"
        and _DASH_RE.fullmatch(separators[0])
        and not span[: groups[0].start()].strip()
    ):
        end = _number_mode_words(groups[1].group(0), modes[0], language, before, after)
        return _RANGE_WORDS[language].format(start=words[0], end=end)

    # 1.2.3 reads with the decimal word; 12.05.2024 is a date.
    dotted = all(separator == "." for separator in separators) and (
        len(groups[-1].group(0)) != 4
    )
    result = words[0]
    for index in range(1, len(words)):
        if dotted:
            joiner = (
                _DECIMAL_WORDS[language]
                if unspaced
                else f" {_DECIMAL_WORDS[language]} "
            )
        elif modes[index - 1] == "digits" and modes[index] == "digits":
            joiner = _LOCALES[language].digit_group_separator
        else:
            joiner = " "
        result += joiner + words[index]
    if span.lstrip().startswith("+"):
        result = f"+{result}" if unspaced else f"+ {result}"
    return result


def _verbalize_numbers(
    text: Traced,
    language: str,
    protected: dict[str, str],
    deferred: dict[str, str],
    number_modes: NumberModes,
) -> Traced:
    """Read every number left in the text in the mode the classifier picks."""
    restored, spans_back = text.restore(protected)
    display = restored.text
    # (start, end, kind) of restored spans in the display text: "frozen" spans
    # (URLs, versions) stay as written, "range"/"ambiguous" spans read by group.
    regions: list[tuple[int, int, str]] = []
    for start, end, placeholder in spans_back:
        kind = deferred.get(placeholder, "frozen")
        if kind != "plain":
            regions.append((start, end, kind))

    def overlaps(start: int, end: int, spans) -> bool:
        return any(start < right and left < end for left, right, *_ in spans)

    # (start, end, kind): "number" and "glued" runs are classified; "spoken"
    # numbers (signed, grouped, decimal, zero-led) read as before.
    items: list[tuple[int, int, str]] = []
    for match in _NUMBER_RE.finditer(display):
        if overlaps(match.start(), match.end(), regions):
            continue
        kind = "number" if re.fullmatch(r"[1-9]\d*", match.group(0)) else "spoken"
        items.append((match.start(), match.end(), kind))
    for match in _DIGIT_RUN_RE.finditer(display):
        if not overlaps(match.start(), match.end(), regions) and not overlaps(
            match.start(), match.end(), items
        ):
            items.append((match.start(), match.end(), "glued"))
    items.sort()
    grouped = [region for region in regions if region[2] != "frozen"]

    spans = [(start, end) for start, end, kind in items if kind != "spoken"]
    for left, right, _ in grouped:
        spans.extend(
            match.span() for match in _DIGIT_RUN_RE.finditer(display, left, right)
        )
    sources = [restored.source_span(start, end) for start, end in spans]
    modes = iter(number_modes(display, spans, sources) if spans else [])

    locale = _LOCALES[language]
    replacements: list[tuple[int, int, str]] = []
    for start, end, kind in items:
        raw = display[start:end]
        before, after = context(display, start, end)
        mode = None if kind == "spoken" else next(modes)
        if after.startswith("°") and locale.degree_words is not None:
            # 30° is degrees; 2° piano an ordinal where the sign stands for º.
            try:
                if mode == "ordinal" and locale.sign_ordinal_words is not None:
                    words = locale.sign_ordinal_words(int(raw), before, after[1:])
                else:
                    singular, plural = locale.degree_words
                    words = _join_quantity_unit(
                        _quantity_words(raw, language),
                        singular if _is_one(raw, language) else plural,
                        language,
                    )
            except (ArithmeticError, KeyError, NotImplementedError, OverflowError, ValueError):
                continue
            replacements.append((start, end + 1, words))
            continue
        if kind == "spoken":
            replacements.append((start, end, _spoken_number(raw, language)))
            continue
        period = _ORDINAL_PERIOD_RE.match(after) if locale.ordinal_period else None
        if mode == "ordinal" and locale.ordinal_period and not period:
            # German ordinals are written with a period: um 20 Uhr is a cardinal.
            mode = "cardinal"
        try:
            words = _number_mode_words(raw, mode, language, before, after)
        except (ArithmeticError, KeyError, NotImplementedError, OverflowError, ValueError):
            continue
        if mode == "ordinal" and period:
            end += 1
            if not period.group("space"):
                words += " "
        if kind == "glued" and language not in _UNSPACED_LANGUAGES:
            if start and display[start - 1].isalpha():
                words = " " + words
            following = display[end : end + 1]
            # German glues a suffix to the number: 90er, 3fach.
            if following.isalpha() and not (language == "de" and following.islower()):
                words += " "
        replacements.append((start, end, words))
    for left, right, _ in grouped:
        span = display[left:right]
        span_modes = [next(modes) for _ in _DIGIT_RUN_RE.finditer(span)]
        # Digit groups are one number: a code read digit by digit anywhere is
        # read that way throughout (11 98765 4321).
        if "digits" in span_modes:
            span_modes = ["digits"] * len(span_modes)
        try:
            words = _group_span_words(
                span, span_modes, language, *context(display, left, right)
            )
        except (ArithmeticError, KeyError, NotImplementedError, OverflowError, ValueError):
            continue
        replacements.append((left, right, words))

    return restored.splice(sorted(replacements))


def verbalize_spoken_text(
    text: str,
    language: str,
    number_modes: NumberModes | None = None,
) -> str:
    """Expand unambiguous written forms for a TTS frontend without a TN stage (see ``verbalize_spoken_traced``)."""
    return verbalize_spoken_traced(text, language, number_modes).text


def verbalize_spoken_traced(
    text: str,
    language: str,
    number_modes: NumberModes | None = None,
) -> Traced:
    """Expand unambiguous written forms for a TTS frontend without a TN stage.

    With ``number_modes``, every number left after the fixed forms (clocks,
    currency, units, ...) is read in the mode it picks from the context:
    cardinal, year, ordinal or digit by digit, including ranges, dates, phone
    numbers and digits glued to words. Without it, bare numbers read as
    cardinals and ambiguous spans stay as written.

    Each character of the result knows where it came from in ``text`` (``Traced.origin``), so the
    front end can apply readings of the written text to it. Without ``number_modes`` the whole
    text is NFKC-normalized first and origins point into that normalized text.
    """
    base = _base_language(language)
    if base not in _SUPPORTED_LANGUAGES:
        return Traced(text)

    if number_modes is None:
        normalized = Traced(unicodedata.normalize("NFKC", text))
    else:
        # Full-width digits and signs normalize one to one: positions hold.
        normalized = Traced(
            _FULLWIDTH_NUMERIC_RE.sub(lambda match: unicodedata.normalize("NFKC", match.group(0)), text)
        )
    protected: dict[str, str] = {}
    # Placeholder -> "range" | "ambiguous" | "plain" for spans read by mode at
    # the end; any other protected span stays as written.
    deferred: dict[str, str] = {}
    normalized = _protect_spans(normalized, _OPAQUE_SPAN_RE, protected)
    normalized = _protect_spans(
        normalized,
        _MACHINE_NUMERIC_RE,
        protected,
        allow_grouped_number=False,
    )
    normalized = normalized.sub(_ALL_DAY_RES[base], _ALL_DAY_WORDS[base])
    normalized = normalized.sub(_ROUND_THE_CLOCK_RE, _ROUND_THE_CLOCK_WORDS[base])
    normalized = apply_language_rules(
        normalized,
        base,
        RuleContext(
            spoken_number=lambda raw: _spoken_number(raw, base),
            digit_words=lambda digits: _digit_words(digits, base),
            currency_words=lambda raw, currency, unit_override: _currency_words(
                raw,
                currency,
                base,
                unit_override=unit_override,
            ),
            clock_words=lambda hour, minute, meridiem: _clock_words(
                hour,
                minute,
                meridiem,
                base,
            ),
        ),
    )
    first = len(protected)
    normalized = _protect_spans(
        normalized,
        _AMBIGUOUS_NUMERIC_RE,
        protected,
    )
    _mark_new_spans(protected, deferred, first, "ambiguous")
    normalized = normalized.sub(_CARBON_DIOXIDE_RE, _CARBON_DIOXIDE_WORDS[base])
    normalized = normalized.sub(
        _COMPACT_TECH_RE,
        lambda match: _compact_tech_words(
            match.group("number"),
            match.group("letter").upper(),
            base,
        ),
    )
    first = len(protected)
    normalized = normalized.sub(
        _RANGE_RE,
        lambda match: _protect_if_unchanged(
            match,
            _RANGE_WORDS[base].format(
                start=_spoken_number(match.group("start"), base),
                end=_spoken_number(match.group("end"), base),
            )
            if (
                len(match.group("start").lstrip("-−"))
                == len(match.group("end").lstrip("-−"))
                if number_modes is None
                # Signed ranges read as cardinals; the rest read by mode.
                else re.match(r"[-−]", match.group(0))
            )
            else match.group(0),
            protected,
        ),
    )
    _mark_new_spans(protected, deferred, first, "range")

    normalized = normalized.sub(
        _CLOCK_RES[base],
        lambda match: _clock_match_words(match, base),
    )
    if _LOCALES[base].bare_hour_clock:
        normalized = normalized.sub(
            _BARE_HOUR_RE,
            lambda match: _clock_words(int(match.group("hour")), None, None, base),
        )
    first = len(protected)
    normalized = normalized.sub(
        _RATE_UNIT_RE,
        lambda match: _protect_if_unchanged(
            match,
            _rate_match_words(match, base),
            protected,
        ),
    )
    normalized = normalized.sub(
        _CURRENCY_RE,
        lambda match: _protect_if_unchanged(
            match,
            _currency_match_words(match, base),
            protected,
        ),
    )
    normalized = normalized.sub(
        _PERCENT_RE,
        lambda match: _join_quantity_unit(
            _spoken_number(match.group("number"), base),
            _PERCENT_WORDS[base],
            base,
        ),
    )
    normalized = normalized.sub(
        _INCH_RE,
        lambda match: _inch_match_words(match, base),
    )
    normalized = normalized.sub(
        _UNIT_RE,
        lambda match: _protect_if_unchanged(
            match,
            _unit_match_words(match, base),
            protected,
        ),
    )
    normalized = normalized.sub(
        _BARE_UNIT_RE,
        lambda match: _bare_unit_words(match, base),
    )
    if number_modes is not None:
        _mark_new_spans(protected, deferred, first, "plain")
        return _verbalize_numbers(
            normalized, base, protected, deferred, number_modes
        )
    normalized = normalized.sub(
        _NUMBER_RE,
        lambda match: _spoken_number(match.group(0), base),
    )
    return normalized.restore(protected)[0]


__all__ = ["NUMBER_MODES", "NumberModes", "unit_word", "verbalize_spoken_text", "verbalize_spoken_traced"]
