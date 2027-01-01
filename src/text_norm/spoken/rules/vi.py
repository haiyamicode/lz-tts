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

_LEFT = r"(?<![\w.,/])"
_RIGHT = r"(?![\w])(?![.,]\d)"
# Shops group thousands with a dot or a comma (199.000đ, 199,000đ); the đồng has no decimals.
_GROUPED = r"\d{1,3}(?:\.\d{3})+|\d{1,3}(?:,\d{3})+"
_DONG_RE = re.compile(rf"{_LEFT}(?P<number>{_GROUPED}|\d+)\s*(?:vnđ|₫|đ){_RIGHT}", re.IGNORECASE)
_GROUPED_VND_RE = re.compile(rf"{_LEFT}(?P<number>\d{{1,3}}(?:,\d{{3}})+)(?=\s*(?:vnd|đồng){_RIGHT})", re.IGNORECASE)
# 199k is 199 nghìn. 2K, 4K, 5K and 8K are also picture sizes and races: a price only next to a price word.
_K = rf"(?:{_GROUPED}|\d+(?:[.,]\d{{1,2}})?)"
_K_RANGE_RE = re.compile(rf"{_LEFT}(?P<start>{_K})k?\s*[-–]\s*(?P<end>{_K})k{_RIGHT}", re.IGNORECASE)
_K_RE = re.compile(rf"{_LEFT}(?P<number>{_K})k{_RIGHT}", re.IGNORECASE)
_PRICE_BEFORE_RE = re.compile(r"(?:giá|chỉ|còn|từ|đến|giảm|tặng|ship|phí|tiền)(?:\s+(?:chỉ|còn|từ|là|có))*\s*$", re.IGNORECASE)
# 3tr, 1,2tr, 1tr2 (1 200 000), 2tr990 (2 990 000).
_TR_RE = re.compile(
    rf"{_LEFT}(?P<number>\d+(?:[.,]\d{{1,2}})?)\s?tr(?:(?P<rest>\d{{1,3}})k?)?{_RIGHT}", re.IGNORECASE
)


def _plain(number: str) -> str:
    return re.sub(r"[.,]", "", number)


def _thousands_words(number: str, context: RuleContext) -> str:
    if re.fullmatch(_GROUPED, number):
        return context.spoken_number(f"{_plain(number)}000")
    return f"{context.spoken_number(number.replace('.', ','))} nghìn"


def _k_words(match: re.Match[str], context: RuleContext) -> str:
    number = match.group("number")
    if len(number) == 1 and not _PRICE_BEFORE_RE.search(match.string[: match.start()]):
        return match.group(0)
    return _thousands_words(number, context)


def _k_range_words(match: re.Match[str], context: RuleContext) -> str:
    return f"{_thousands_words(match.group('start'), context)} đến {_thousands_words(match.group('end'), context)}"


def _million_words(match: re.Match[str], context: RuleContext) -> str:
    number, rest = match.group("number"), match.group("rest")
    if rest is None:
        return f"{context.spoken_number(number.replace('.', ','))} triệu"
    if not number.isdigit():
        return match.group(0)
    return context.spoken_number(f"{number}{rest.ljust(3, '0')}000")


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
    text = text.sub(
        _DONG_RE,
        lambda match: context.currency_words(_plain(match.group("number")), "VND", "đồng"),
    )
    text = text.sub(_GROUPED_VND_RE, lambda match: context.spoken_number(_plain(match.group("number"))))
    text = text.sub(_K_RANGE_RE, lambda match: _k_range_words(match, context))
    text = text.sub(_K_RE, lambda match: _k_words(match, context))
    text = text.sub(_TR_RE, lambda match: _million_words(match, context))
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
