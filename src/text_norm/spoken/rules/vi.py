"""Vietnamese-only spoken normalization rules."""

from __future__ import annotations

import re
from datetime import date

from ..traced import Traced
from .base import RuleContext

_NUMERIC_TOKEN = r"\d+(?:(?:[.,])\d+)*"
_LEGAL_DOCUMENT_RE = re.compile(
    r"(?<![\w/])"
    r"(?P<number>\d{1,4})\s*/\s*"
    r"(?P<year>(?:19|20)\d{2})\s*/\s*"
    r"(?P<code>[A-Za-zÀ-ỹĐđ]+(?:-[A-Za-zÀ-ỹĐđ0-9]+)*)"
    r"(?![\w/])"
)
_DATE_RE = re.compile(
    r"(?<!\w)(?P<label>ngày\s+)?"
    r"(?P<day>0?[1-9]|[12]\d|3[01])\s*/\s*"
    r"(?P<month>0?[1-9]|1[0-2])\s*/\s*"
    r"(?P<year>(?:19|20)\d{2})(?![\w/])",
    re.IGNORECASE,
)
_CLOCK_RE = re.compile(
    r"(?<![\w/])(?P<hour>[01]?\d|2[0-3])\s*giờ\s*"
    r"(?P<minute>[0-5]\d)(?![\w/])",
    re.IGNORECASE,
)


def _legal_document_words(
    match: re.Match[str],
    context: RuleContext,
) -> str:
    return " ".join(
        (
            context.spoken_number(match.group("number")),
            context.digit_words(match.group("year")),
            match.group("code"),
        )
    )


def _date_words(match: re.Match[str], context: RuleContext) -> str:
    label = match.group("label")
    day = int(match.group("day"))
    month = int(match.group("month"))
    year = int(match.group("year"))
    try:
        date(year, month, day)
    except ValueError:
        return match.group(0)
    prefix = "Ngày" if label and label[0].isupper() else "ngày"
    return (
        f"{prefix} {context.spoken_number(str(day))} "
        f"tháng {'tư' if month == 4 else context.spoken_number(str(month))} "
        f"năm {context.spoken_number(str(year))}"
    )


def apply(text: Traced, context: RuleContext) -> Traced:
    text = text.sub(
        _LEGAL_DOCUMENT_RE,
        lambda match: _legal_document_words(match, context),
    )
    text = text.sub(_DATE_RE, lambda match: _date_words(match, context))
    text = text.sub(
        _CLOCK_RE,
        lambda match: context.clock_words(
            int(match.group("hour")),
            int(match.group("minute")),
            None,
        ),
    )
    return text
