"""The semantic classifier: one model for every reading the text front end picks from context.

Each facet is a kind of span with its own labels:

- ``number``: every digit run. cardinal ("1982 apples"), year ("in 1982"), ordinal ("May 3") or
  digits ("PIN 4821"); ``text_norm.spoken`` reads it in that mode with the language's rules.
- ``caps``: every all-caps word of 2+ letters, and a capital letter standing next to one. lower
  (a headline or shouted word), title (a name, a sentence start) or caps (an acronym).
- ``slash``: every run of non-space characters with a slash and a letter. comma (he/she: a short
  pause), join (AC/DC: no pause), per ($5/month: the language's "per") or slash (/usr/bin: kept).
- ``roman``: every Roman numeral written in capitals (a lone I, V, X, L, C, D, M too; fr with its
  ordinal ending, XIXe, Ier) and every lower-case one in parentheses, (iv). keep (the pronoun I,
  vitamin C, CD, Malcolm X), cardinal (World War II, thế kỷ XXI, Louis XIV in French), ordinal
  (XIXe siècle, das II. Vatikanische Konzil, Thế chiến II), regnal / regnal_f (after a man's /
  woman's name: Henry VIII, Isabel II; the language decides the words) or year (MMXXIV).
- ``replacement``: every token a replacement rule (``data/replacements/rules.jsonl``) matches and
  does not always replace. keep, or replace (vi "AI" the technology reads "ây ai", "ai" is "who").

One head on the frozen multilingual DistilBERT decides them all. The facet is a learned embedding
added to the head's query, and each facet's logits are its own slice of the label union. The
encoder reads two views of every text, as written and with its all-caps words lower-cased (a
dictionary word then reads as a word, an acronym stays a string of letters), and the head sees the
tokens of both views. Three heads trained on different seeds average their probabilities.

``analyze`` finds every span of the facets asked for and classifies them in one batch: one call
returns everything that applies to a text. Trained by ``scripts/train_semantic_classifier.py`` on
the hand-written ``scripts/semantic_samples/*.tsv``.

Usage:
    from piper.semantic_classifier import get_semantic_classifier

    get_semantic_classifier().analyze("In 1982 THE WHO played AC/DC songs.", "en")
    # Analysis(numbers=[(3, 7, "year")], caps=[(9, 12, "title"), (13, 16, "caps"), (24, 26, "caps"),
    #          (27, 29, "caps")], slashes=[(24, 29, "join")], replacements=[])
"""

from __future__ import annotations

import logging
import os
import re
import threading
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from .hf_cache import get_shared_hf_encoder, resolve_hf_tokenizer_path

_LOGGER = logging.getLogger(__name__)

ARCHITECTURE = "semantic_classifier_v1"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "data" / "semantic-classifier" / "best.pt"
CONTEXT_MODEL = "distilbert/distilbert-base-multilingual-cased"
CONTEXT_HIDDEN = 768
MAX_BERT_TOKENS = 128
_EMBED_DIM = 256
_DROPOUT = 0.1

FACETS: dict[str, Tuple[str, ...]] = {
    "number": ("cardinal", "year", "ordinal", "digits"),
    "caps": ("lower", "title", "caps"),
    "slash": ("comma", "join", "per", "slash"),
    "replacement": ("keep", "replace"),
    "roman": ("keep", "cardinal", "ordinal", "regnal", "regnal_f", "year"),
}
FACET_NAMES: Tuple[str, ...] = tuple(FACETS)
LABELS: Tuple[str, ...] = tuple(label for labels in FACETS.values() for label in labels)
_FACET_OFFSETS = {
    name: sum(len(FACETS[other]) for other in FACET_NAMES[:index]) for index, name in enumerate(FACET_NAMES)
}

Span = Tuple[int, int]
Query = Tuple[str, int, int]  # (facet, start, end)


# --------------------------------------------------------------------------- spans


# Chinese, Japanese and Korean script, written without spaces: never part of a Latin word (AI
# in "AI技术", II in "伊丽莎白II世"), and caseless, so a run of it is no all-caps word.
_CJK = "\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef"
_WORD_RE = re.compile(rf"[^\W\d_{_CJK}]+")
_DIGIT_RUN_RE = re.compile(r"\d+")
_SLASH_RUN_RE = re.compile(r"\S*/\S*")
_SLASH_TRIM = "\"'“”‘’«»()[]{}.,;:!?…"


def base_language(language: Optional[str]) -> str:
    return re.split(r"[-_]", language or "")[0].lower()


def upper(word: str, language: Optional[str]) -> str:
    if base_language(language) in ("tr", "az"):
        word = word.replace("i", "İ").replace("ı", "I")
    return word.upper()


def lower(word: str, language: Optional[str]) -> str:
    if base_language(language) in ("tr", "az"):
        word = word.replace("I", "ı").replace("İ", "i")
    return word.lower()


def number_spans(text: str) -> List[Span]:
    """Every digit run."""
    return [match.span() for match in _DIGIT_RUN_RE.finditer(text)]


def caps_spans(text: str) -> List[Span]:
    """Every all-caps word of 2+ letters, and a capital letter standing alone next to one (the Y
    of "UE Y EE. UU."); elsewhere a lone capital is as the writer meant it (I, Plan B)."""
    words = list(_WORD_RE.finditer(text))
    caps = [len(w.group(0)) >= 2 and w.group(0).isupper() for w in words]
    return [
        w.span()
        for i, w in enumerate(words)
        if caps[i]
        or (
            len(w.group(0)) == 1
            and w.group(0).isupper()
            and ((i > 0 and caps[i - 1]) or (i + 1 < len(words) and caps[i + 1]))
        )
    ]


def slash_spans(text: str) -> List[Span]:
    """Every run of non-space characters with a slash and a letter, without the quotes, brackets
    and sentence punctuation around it. Slashes between digits only are numbers."""
    spans = []
    for match in _SLASH_RUN_RE.finditer(text):
        start, end = match.span()
        while start < end and text[start] in _SLASH_TRIM:
            start += 1
        while end > start and text[end - 1] in _SLASH_TRIM:
            end -= 1
        run = text[start:end]
        if "/" in run and any(char.isalpha() for char in run):
            spans.append((start, end))
    return spans


def lowered_view(text: str, language: Optional[str], spans: Sequence[Span]) -> Tuple[str, List[Span]]:
    """The text with its all-caps words lower-cased, and ``spans`` moved onto it.

    Spans start and end on word boundaries, so a span edge never falls inside a caps word.
    """
    pieces, edits, cursor, shift = [], [], 0, 0
    for start, end in caps_spans(text):
        word = lower(text[start:end], language)
        pieces += [text[cursor:start], word]
        shift += len(word) - (end - start)
        edits.append((end, shift))
        cursor = end
    pieces.append(text[cursor:])
    ends = [end for end, _ in edits]

    def move(position: int) -> int:
        index = bisect_left(ends, position + 1) - 1  # caps words ending at or before the position
        return position + (edits[index][1] if index >= 0 else 0)

    return "".join(pieces), [(move(start), move(end)) for start, end in spans]


# --------------------------------------------------------------------------- encoder windows


@dataclass
class SpanWindows:
    """Token windows around spans: unique windows plus each span's window and tokens."""

    input_ids: torch.Tensor  # [windows, length]
    attention_mask: torch.Tensor  # [windows, length] bool
    window_index: torch.Tensor  # [spans]
    word_token_mask: torch.Tensor  # [spans, length] bool


SHARED_WINDOW_CONTEXT = 32


def span_windows(tokenizer, text: str, spans: Sequence[Span]) -> SpanWindows:
    """Center a window of at most ``MAX_BERT_TOKENS`` tokens on each span.

    The text is tokenized once; spans whose windows coincide (every span of a short text) share
    one encoder row, and in a long text a span reuses an earlier window that already gives it
    ``SHARED_WINDOW_CONTEXT`` tokens on each side (or reaches the text's end there), so a text
    full of short spans (the pronoun I) costs one row per stretch, not one per span.
    """
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]
    starts = [start for start, _ in offsets]
    ends = [end for _, end in offsets]
    budget = MAX_BERT_TOKENS - 2

    windows: dict[Tuple[int, int], int] = {}
    span_rows: List[Tuple[int, int, int, int]] = []
    for start, end in spans:
        candidates = range(bisect_right(ends, start), bisect_left(starts, end))
        covered = [i for i in candidates if offsets[i][0] < end and offsets[i][1] > start]
        if not covered:
            nearest = min(bisect_left(starts, start), max(len(ids) - 1, 0))
            covered = [nearest]
        first, last = covered[0], min(covered[-1], covered[0] + budget - 1)
        shared = next(
            (
                (left, right)
                for left, right in reversed(windows)
                if (left == 0 or first - left >= SHARED_WINDOW_CONTEXT)
                and (right == len(ids) or right - 1 - last >= SHARED_WINDOW_CONTEXT)
                and left <= first and last < right
            ),
            None,
        )
        if shared is not None:
            span_rows.append((windows[shared], shared[0], first, last))
            continue
        if len(ids) <= budget:
            left = 0
        else:
            left = first - (budget - (last - first + 1)) // 2
            left = max(0, min(left, len(ids) - budget))
        right = min(len(ids), left + budget)
        window = windows.setdefault((left, right), len(windows))
        span_rows.append((window, left, first, last))

    length = max(right - left for left, right in windows) + 2 if windows else 2
    input_ids = torch.full((len(windows), length), tokenizer.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(windows), length), dtype=torch.bool)
    for (left, right), row in windows.items():
        window_ids = [tokenizer.cls_token_id, *ids[left:right], tokenizer.sep_token_id]
        input_ids[row, : len(window_ids)] = torch.tensor(window_ids)
        attention_mask[row, : len(window_ids)] = True

    word_token_mask = torch.zeros((len(span_rows), length), dtype=torch.bool)
    for i, (_, left, first, last) in enumerate(span_rows):
        word_token_mask[i, first - left + 1 : last - left + 2] = True
    window_index = torch.tensor([row for row, *_ in span_rows], dtype=torch.long)
    return SpanWindows(input_ids, attention_mask, window_index, word_token_mask)


@dataclass
class SpanFeatures:
    """One span seen by the encoder in both views: (hidden [tokens, H], attention, word mask) each."""

    written: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    lowered: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@torch.no_grad()
def encode_spans(
    tokenizer,
    bert,
    device: torch.device,
    items: Sequence[Tuple[str, Optional[str], Sequence[Span]]],
    max_rows: int = 64,
    store_dtype: Optional[torch.dtype] = None,
) -> List[List[SpanFeatures]]:
    """Encode (text, language, spans) items: the windows of every view of every text go through
    the encoder together, ``max_rows`` at a time. A text without caps words is its own lowered
    view and is encoded once. ``store_dtype`` keeps the hidden states as copies in that dtype
    (the trainer holds thousands of them)."""
    jobs = []  # (item index, SpanWindows per view)
    for index, (text, language, spans) in enumerate(items):
        if not spans:
            continue
        lowered_text, lowered_spans = lowered_view(text, language, spans)
        views = [span_windows(tokenizer, text, spans)]
        if lowered_text != text:
            views.append(span_windows(tokenizer, lowered_text, lowered_spans))
        jobs.append((index, views))

    rows = [(windows, row) for _, views in jobs for windows in views for row in range(windows.input_ids.size(0))]
    hidden_rows: List[torch.Tensor] = []
    for first in range(0, len(rows), max_rows):
        chunk = rows[first : first + max_rows]
        length = max(windows.input_ids.size(1) for windows, _ in chunk)
        input_ids = torch.full((len(chunk), length), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(chunk), length), dtype=torch.bool)
        for i, (windows, row) in enumerate(chunk):
            width = windows.input_ids.size(1)
            input_ids[i, :width] = windows.input_ids[row]
            attention[i, :width] = windows.attention_mask[row]
        hidden = bert(input_ids=input_ids.to(device), attention_mask=attention.to(device)).last_hidden_state
        for i, (windows, _) in enumerate(chunk):
            row_hidden = hidden[i, : windows.input_ids.size(1)]
            hidden_rows.append(row_hidden if store_dtype is None else row_hidden.to(dtype=store_dtype).clone())

    out: List[List[SpanFeatures]] = [[] for _ in items]
    cursor = 0
    for index, views in jobs:
        per_view = []
        for windows in views:
            count = windows.input_ids.size(0)
            view_rows = hidden_rows[cursor : cursor + count]
            cursor += count
            attention, words = windows.attention_mask.to(device), windows.word_token_mask.to(device)
            per_view.append(
                [(view_rows[row], attention[row], words[i]) for i, row in enumerate(windows.window_index.tolist())]
            )
        lowered = per_view[-1]
        out[index] = [SpanFeatures(written, low) for written, low in zip(per_view[0], lowered)]
    return out


def stack_features(features: Sequence[SpanFeatures], device: torch.device) -> Tuple[torch.Tensor, ...]:
    """Batch tensors for the head: the written view's tokens fill the first H channels and the
    lowered view's tokens, after them on the token axis, the last H."""

    def padded(view: str, part: int) -> torch.Tensor:
        return pad_sequence([getattr(feature, view)[part].to(device) for feature in features], batch_first=True)

    written, lowered = padded("written", 0), padded("lowered", 0)
    size, split = written.size(-1), written.size(1)
    hidden = torch.zeros(len(features), split + lowered.size(1), 2 * size, device=device)
    hidden[:, :split, :size] = written
    hidden[:, split:, size:] = lowered
    attention = torch.cat([padded("written", 1), padded("lowered", 1)], dim=1)
    words = torch.cat([padded("written", 2), padded("lowered", 2)], dim=1)
    return hidden, attention, words


# --------------------------------------------------------------------------- model


class SemanticClassifier(nn.Module):
    """Classifies a target span in its context, for one facet.

    The target's mean token vector (plus the facet's embedding) queries the context by
    cross-attention; [target, attended, target * attended, target - attended] goes through an MLP
    to the label union, and the logits outside the facet's slice are masked.
    """

    def __init__(self, context_hidden_size: int = 2 * CONTEXT_HIDDEN):
        super().__init__()
        self.facet_embedding = nn.Embedding(len(FACET_NAMES), _EMBED_DIM)
        self.target_proj = nn.Sequential(
            nn.Linear(context_hidden_size, _EMBED_DIM), nn.LayerNorm(_EMBED_DIM), nn.GELU(), nn.Dropout(_DROPOUT)
        )
        self.context_proj = nn.Sequential(
            nn.Linear(context_hidden_size, _EMBED_DIM), nn.LayerNorm(_EMBED_DIM), nn.GELU(), nn.Dropout(_DROPOUT)
        )
        self.cross_attention = nn.MultiheadAttention(_EMBED_DIM, num_heads=4, dropout=_DROPOUT, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(_EMBED_DIM * 4, _EMBED_DIM),
            nn.LayerNorm(_EMBED_DIM),
            nn.GELU(),
            nn.Dropout(_DROPOUT),
            nn.Linear(_EMBED_DIM, _EMBED_DIM // 2),
            nn.GELU(),
            nn.Dropout(_DROPOUT),
            nn.Linear(_EMBED_DIM // 2, len(LABELS)),
        )
        mask = torch.zeros(len(FACET_NAMES), len(LABELS), dtype=torch.bool)
        for index, name in enumerate(FACET_NAMES):
            mask[index, _FACET_OFFSETS[name] : _FACET_OFFSETS[name] + len(FACETS[name])] = True
        self.register_buffer("facet_labels", mask, persistent=False)

    def forward(
        self,
        context_hidden: torch.Tensor,
        context_mask: torch.Tensor,
        word_token_mask: torch.Tensor,
        facets: torch.Tensor,
    ) -> torch.Tensor:
        context = self.context_proj(context_hidden)
        mask = (word_token_mask & context_mask).unsqueeze(-1)
        target_raw = (context_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        target = self.target_proj(target_raw) + self.facet_embedding(facets)
        attended, _ = self.cross_attention(
            target.unsqueeze(1), context, context, key_padding_mask=~context_mask, need_weights=False
        )
        attended = attended.squeeze(1)
        logits = self.classifier(torch.cat([target, attended, target * attended, target - attended], dim=-1))
        return logits.masked_fill(~self.facet_labels[facets], -1e4)


def facet_ids(facets: Iterable[str], device=None) -> torch.Tensor:
    return torch.tensor([FACET_NAMES.index(facet) for facet in facets], dtype=torch.long, device=device)


_ROMAN_NUMERAL_RE = re.compile(r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")
# A capital numeral, with French's ordinal endings (checked below); not glued to a word, a digit,
# a hyphen before it or C++/C#/M&M, nor I'm / I'll (a possessive VIII's is fine).
# A letter or digit next to the numeral makes it part of a word, unless it is Chinese, Japanese or
# Korean script, written without spaces (亨利VIII, II型, 第IV章).
_WORD_CHAR = rf"(?![{_CJK}])\w"
_ROMAN_TOKEN_RE = re.compile(
    rf"(?<![&@#/\\-])(?<!{_WORD_CHAR})(?P<numeral>[MDCLXVI]+)"
    r"(?P<suffix>ères|ère|ers|er|res|re|èmes|ème|emes|eme|es|e|ᵉʳ|ʳᵉ|ᵉ)?"
    rf"(?!{_WORD_CHAR}|[+#&]|['’](?!s\b))"
)
_ROMAN_PAREN_RE = re.compile(r"(?<=\()[mdclxvi]+(?=\))")
_FIRST_SUFFIXES = frozenset({"er", "ers", "re", "res", "ère", "ères", "ᵉʳ", "ʳᵉ"})


def roman_spans(text: str, language: Optional[str] = None) -> List[Span]:
    """Every Roman numeral in capitals, a lone letter too (the reading decides: I the pronoun, C
    the vitamin), and every lower-case one in parentheses, (iv). In French an ordinal ending is
    part of the span: Ier, Ire (first only), IIe, XIXe, XIXème (not after a lone I, L, C, D or M:
    Le, De, Mes are words)."""
    french = base_language(language) == "fr"
    spans = []
    for match in _ROMAN_TOKEN_RE.finditer(text):
        numeral, suffix = match.group("numeral"), match.group("suffix")
        if not _ROMAN_NUMERAL_RE.fullmatch(numeral):
            continue
        if suffix:
            first = suffix in _FIRST_SUFFIXES
            if not french or (first and numeral != "I") or (not first and len(numeral) == 1 and numeral not in "VX"):
                continue
        spans.append(match.span())
    for match in _ROMAN_PAREN_RE.finditer(text):
        if _ROMAN_NUMERAL_RE.fullmatch(match.group(0).upper()):
            spans.append(match.span())
    return sorted(spans)


def label_id(facet: str, label: str) -> int:
    return _FACET_OFFSETS[facet] + FACETS[facet].index(label)


# --------------------------------------------------------------------------- inference


@dataclass
class Analysis:
    """Every span of a text the facets decide, as (start, end, label); ``replacements`` holds the
    approved ones only, as (start, end, replacement), rules that always replace included."""

    numbers: List[Tuple[int, int, str]] = field(default_factory=list)
    caps: List[Tuple[int, int, str]] = field(default_factory=list)
    slashes: List[Tuple[int, int, str]] = field(default_factory=list)
    replacements: List[Tuple[int, int, str]] = field(default_factory=list)
    romans: List[Tuple[int, int, str]] = field(default_factory=list)


_ANALYSIS_FIELDS = {"number": "numbers", "caps": "caps", "slash": "slashes", "roman": "romans"}
_SPAN_FINDERS = {"number": number_spans, "caps": caps_spans, "slash": slash_spans, "roman": roman_spans}


class SemanticClassifierRunner:
    """The trained heads with the shared encoder."""

    def __init__(self, checkpoint_path: Path = DEFAULT_CHECKPOINT, device: Optional[str] = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._models: List[SemanticClassifier] = []
        self._bert = None
        self._tokenizer = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._models:
                return
            _LOGGER.info("Loading semantic classifier from %s", self.checkpoint_path)
            ckpt = torch.load(self.checkpoint_path, map_location=self.device)
            if ckpt.get("facets") != {name: list(labels) for name, labels in FACETS.items()}:
                raise ValueError(f"{self.checkpoint_path} was trained for other facets: {ckpt.get('facets')}")
            context_model = ckpt.get("context_model_name", CONTEXT_MODEL)

            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                resolve_hf_tokenizer_path(context_model), local_files_only=True, use_fast=True
            )
            self._bert = get_shared_hf_encoder(
                context_model,
                device=self.device,
                dtype=torch.float32,
                local_files_only=any(
                    os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}
                    for name in ("TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE")
                ),
            )
            models = []
            for state in ckpt["model_state_dicts"]:
                model = SemanticClassifier(ckpt.get("context_hidden_size", 2 * CONTEXT_HIDDEN)).to(self.device)
                model.load_state_dict(state)
                model.eval()
                models.append(model)
            self._models = models

    @torch.inference_mode()
    def classify(
        self, items: Sequence[Tuple[str, Optional[str], Sequence[Query]]], batch_size: int = 256
    ) -> List[List[str]]:
        """Labels for (text, language, [(facet, start, end), ...]) items, all in one batch."""
        if not any(queries for _, _, queries in items):
            return [[] for _ in items]
        self.load()
        features = encode_spans(
            self._tokenizer,
            self._bert,
            self.device,
            [(text, language, [(start, end) for _, start, end in queries]) for text, language, queries in items],
        )
        flat = [(f, facet) for item, (_, _, queries) in zip(features, items) for f, (facet, _, _) in zip(item, queries)]
        predictions: List[str] = []
        for first in range(0, len(flat), batch_size):
            chunk = flat[first : first + batch_size]
            hidden, attention, words = stack_features([f for f, _ in chunk], self.device)
            facets = facet_ids((facet for _, facet in chunk), self.device)
            probs = sum(model(hidden, attention, words, facets).softmax(-1) for model in self._models)
            predictions.extend(LABELS[i] for i in probs.argmax(-1).tolist())
        out, cursor = [], 0
        for _, _, queries in items:
            out.append(predictions[cursor : cursor + len(queries)])
            cursor += len(queries)
        return out

    def analyze_many(
        self,
        items: Sequence[Tuple[str, Optional[str]]],
        facets: Sequence[str] = FACET_NAMES,
    ) -> List[Analysis]:
        """Find every span of ``facets`` in each (text, language) and classify them all at once.

        Replacement spans come from the rules (``piper.context_replacer``); a rule that always
        replaces needs no model.
        """
        unknown = set(facets) - set(FACET_NAMES)
        if unknown:
            raise ValueError(f"unknown facets: {sorted(unknown)}")
        analyses = [Analysis() for _ in items]
        queries: List[List[Query]] = [[] for _ in items]
        rule_matches: List[list] = [[] for _ in items]
        for index, (text, language) in enumerate(items):
            for facet in facets:
                if facet == "roman":
                    queries[index].extend((facet, start, end) for start, end in roman_spans(text, language))
                elif facet in _SPAN_FINDERS:
                    queries[index].extend((facet, start, end) for start, end in _SPAN_FINDERS[facet](text))
        if "replacement" in facets:
            from .context_replacer import get_replacer

            replacer = get_replacer(device=str(self.device))
            for index, (text, language) in enumerate(items):
                for match in replacer.find_matches(text, language):
                    if match.rule.always_replace:
                        analyses[index].replacements.append((match.start, match.end, match.rule.replacement))
                    else:
                        rule_matches[index].append(match)
                        queries[index].append(("replacement", match.start, match.end))

        labels = self.classify([(text, language, q) for (text, language), q in zip(items, queries)])
        for analysis, item_queries, item_labels, matches in zip(analyses, queries, labels, rule_matches):
            pending = iter(matches)
            for (facet, start, end), label in zip(item_queries, item_labels):
                if facet == "replacement":
                    match = next(pending)
                    if label == "replace":
                        analysis.replacements.append((start, end, match.rule.replacement))
                else:
                    getattr(analysis, _ANALYSIS_FIELDS[facet]).append((start, end, label))
            analysis.replacements.sort()
        return analyses

    def analyze(self, text: str, language: Optional[str], facets: Sequence[str] = FACET_NAMES) -> Analysis:
        return self.analyze_many([(text, language)], facets)[0]


_runner: Optional[SemanticClassifierRunner] = None
_runner_lock = threading.Lock()


def get_semantic_classifier(
    checkpoint_path: Optional[Path] = None,
    device: Optional[str] = None,
) -> SemanticClassifierRunner:
    """Get or create the global semantic classifier."""
    global _runner
    with _runner_lock:
        if _runner is None:
            _runner = SemanticClassifierRunner(checkpoint_path or DEFAULT_CHECKPOINT, device)
        return _runner


def release_semantic_classifier() -> None:
    global _runner
    with _runner_lock:
        _runner = None
