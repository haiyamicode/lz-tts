"""Context-aware text replacement rules (``data/replacements/rules.jsonl``).

ICU word segmentation + a token lookup and regex pattern rules find the matches; a rule
that always replaces applies as is, the others are decided in context by the semantic
classifier's replacement facet (``piper.semantic_classifier``).

Usage:
    from piper.context_replacer import get_replacer

    replacer = get_replacer()
    result = replacer.apply_replacements("hệ thống AI mới ra mắt", language="vi-VN")
    # result: "hệ thống ây ai mới ra mắt"
"""

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .word_segmentation import icu_word_spans as _icu_word_spans

_LOGGER = logging.getLogger(__name__)

DEFAULT_RULES = Path(__file__).resolve().parents[2] / "data" / "replacements" / "rules.jsonl"


def _same_language(rule_language: str, language: Optional[str]) -> bool:
    """A rule applies when it names no language or the same base language ("vi-VN" ~ "vi")."""
    if not rule_language or not language:
        return True
    return re.split(r"[-_]", rule_language)[0].lower() == re.split(r"[-_]", language)[0].lower()


@dataclass
class _RuleEntry:
    token: str
    replacement: str
    language: str = ""
    always_replace: bool = False
    case_sensitive: bool = False  # only the exact token spelling matches (vi "AI", never "ai" = who)


_TRANSFORMS: Dict[str, Callable] = {}


def _get_num2words(lang: str) -> Callable:
    """Get a num2words function for a specific language, cached."""
    key = f"num2words:{lang}"
    if key not in _TRANSFORMS:
        from num2words import num2words as _n2w

        def _convert(s: str, _lang: str = lang) -> str:
            normalized = s.strip()
            if re.fullmatch(r"\d{1,3}(?:[.,]\d{3}){1,}", normalized):
                value = int(re.sub(r"[.,]", "", normalized))
            elif re.fullmatch(r"\d+[.,]\d+", normalized):
                value = float(normalized.replace(",", "."))
            else:
                value = int(normalized)
            return _n2w(value, lang=_lang)

        _TRANSFORMS[key] = _convert
    return _TRANSFORMS[key]


@dataclass
class _PatternRule:
    pattern: re.Pattern
    replacement_template: str
    language: str = ""
    always_replace: bool = True
    transforms: Dict[int, Callable] = field(default_factory=dict)

    def expand(self, match: re.Match) -> str:
        result = self.replacement_template
        for i, group in enumerate(match.groups(), 1):
            value = group
            fn = self.transforms.get(i)
            if fn:
                value = fn(group)
            result = result.replace(f"${i}", value)
        return result


@dataclass
class _Match:
    start: int
    end: int
    word: str
    rule: _RuleEntry
    text_idx: int = 0


def _segment_and_find_matches(
    text: str,
    text_idx: int,
    lookup: Dict[str, _RuleEntry],
    language: Optional[str] = None,
) -> List[_Match]:
    """Segment text with ICU, then space-split safety, then look up in dict."""
    locale = language or "und"
    icu_spans = _icu_word_spans(text, locale)

    matches: List[_Match] = []
    for span_start, span_end, piece in icu_spans:
        sub_start = span_start
        for sub_piece in piece.split():
            sub_end = sub_start + len(sub_piece)
            entry = lookup.get(sub_piece.lower())
            if entry is not None and entry.case_sensitive and sub_piece != entry.token:
                entry = None
            if entry is not None:
                if _same_language(entry.language, language):
                    matches.append(_Match(
                        start=sub_start,
                        end=sub_end,
                        word=sub_piece,
                        rule=_RuleEntry(
                            token=entry.token,
                            replacement=entry.replacement,
                            language=entry.language,
                            always_replace=entry.always_replace,
                            case_sensitive=entry.case_sensitive,
                        ),
                        text_idx=text_idx,
                    ))
            sub_start = sub_end + 1

    matches.sort(key=lambda m: m.start)
    return matches


def _find_pattern_matches(
    text: str,
    text_idx: int,
    pattern_rules: List[_PatternRule],
    language: Optional[str] = None,
) -> List[_Match]:
    """Run regex pattern rules against text, return matches with computed replacements."""
    matches: List[_Match] = []
    for pr in pattern_rules:
        if not _same_language(pr.language, language):
            continue
        for m in pr.pattern.finditer(text):
            replacement = pr.expand(m)
            matches.append(_Match(
                start=m.start(),
                end=m.end(),
                word=m.group(0),
                rule=_RuleEntry(
                    token=m.group(0),
                    replacement=replacement,
                    language=pr.language,
                    always_replace=pr.always_replace,
                ),
                text_idx=text_idx,
            ))
    matches.sort(key=lambda m: m.start)
    return matches


class ContextReplacer:
    """The replacement rules, matched in a text and resolved by the semantic classifier."""

    def __init__(self, rules_path: Path = DEFAULT_RULES, device: Optional[str] = None):
        self.device = device
        self._rules_path = rules_path
        self._lookup: Dict[str, _RuleEntry] = {}
        self._pattern_rules: List[_PatternRule] = []
        self._loaded = False
        self._lock = threading.Lock()

    def _load_rules(self) -> None:
        with self._lock:
            if self._loaded:
                return
            with open(self._rules_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rule = json.loads(line)
                    if "pattern" in rule:
                        lang = rule.get("language", "")
                        base_lang = lang.split("-")[0] if lang else "en"
                        transforms: Dict[int, Callable] = {}
                        for group_str, fn_name in rule.get("transforms", {}).items():
                            if fn_name == "num2words":
                                transforms[int(group_str)] = _get_num2words(base_lang)
                        self._pattern_rules.append(_PatternRule(
                            pattern=re.compile(rule["pattern"]),
                            replacement_template=rule["replacement"],
                            language=lang,
                            always_replace=rule.get("always_replace", True),
                            transforms=transforms,
                        ))
                    elif "token" in rule:
                        self._lookup[rule["token"].lower()] = _RuleEntry(
                            token=rule["token"],
                            replacement=rule.get("replacement", ""),
                            language=rule.get("language", ""),
                            always_replace=rule.get("always_replace", False),
                            case_sensitive=rule.get("case_sensitive", False),
                        )
            self._loaded = True
            _LOGGER.info("Context replacement rules loaded (%d tokens, %d patterns)", len(self._lookup), len(self._pattern_rules))

    def load(self) -> None:
        """Load the rules and the semantic classifier that decides the contextual ones."""
        self._load_rules()
        if any(not entry.always_replace for entry in self._lookup.values()) or any(
            not rule.always_replace for rule in self._pattern_rules
        ):
            self._classifier().load()

    def _classifier(self):
        from .semantic_classifier import get_semantic_classifier

        return get_semantic_classifier(device=self.device)

    def find_matches(self, text: str, language: Optional[str] = None) -> List[_Match]:
        """Every rule match in ``text`` (token rules by ICU word, then pattern rules), by start."""
        self._load_rules()
        matches = _segment_and_find_matches(text, 0, self._lookup, language)
        matches.extend(_find_pattern_matches(text, 0, self._pattern_rules, language))
        matches.sort(key=lambda m: m.start)
        return matches

    def resolve_all_many(
        self, texts: List[str], language: Optional[str] = None,
    ) -> List[List[Tuple[str, int, int, str]]]:
        """The approved (word, start, end, replacement) of each text, one classifier batch."""
        self._load_rules()
        matches = [self.find_matches(text, language) for text in texts]
        if not any(not m.rule.always_replace for item in matches for m in item):
            return [[(text[m.start : m.end], m.start, m.end, m.rule.replacement) for m in item] for text, item in zip(texts, matches)]
        analyses = self._classifier().analyze_many([(text, language) for text in texts], ["replacement"])
        return [
            [(text[start:end], start, end, replacement) for start, end, replacement in analysis.replacements]
            for text, analysis in zip(texts, analyses)
        ]

    def resolve_all(self, text: str, language: Optional[str] = None) -> List[Tuple[str, int, int, str]]:
        return self.resolve_all_many([text], language)[0]

    def apply_replacements_many(self, texts: List[str], language: Optional[str] = None) -> List[str]:
        """Apply the approved replacements to each text."""
        results = []
        for text, replacements in zip(texts, self.resolve_all_many(texts, language)):
            for _word, start, end, replacement in sorted(replacements, key=lambda r: r[1], reverse=True):
                text = text[:start] + replacement + text[end:]
            results.append(text)
        return results

    def apply_replacements(self, text: str, language: Optional[str] = None) -> str:
        return self.apply_replacements_many([text], language)[0]


_replacer: Optional[ContextReplacer] = None


def get_replacer(rules_path: Optional[Path] = None, device: Optional[str] = None) -> ContextReplacer:
    """Get or create the global context replacer."""
    global _replacer
    if _replacer is None:
        _replacer = ContextReplacer(rules_path or DEFAULT_RULES, device)
    return _replacer
