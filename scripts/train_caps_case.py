"""Train the all-caps casing classifier (piper.caps_case): lower / Title / CAPS per all-caps word.

The context replacer head with three outputs on the frozen multilingual DistilBERT (the
encoder the number modes share), trained on the hand-written ``caps_case_samples.tsv``.
The encoder reads two views of the text: as written, capitals and all, and with the words
being decided lower-cased (a dictionary word then reads as one, an acronym stays a string of
letters); the head sees both views' tokens side by side. Features are computed once; only
the head trains and its weights are averaged over the second half of training. 5-fold
cross-validation (stratified by language) scores that; the heads then retrain on every line.
Three heads (different seeds) are trained and their probabilities averaged.

Usage:
    uv run python scripts/train_caps_case.py --output local/exp/caps-case/caps.pt

Sample format: see the header of ``scripts/caps_case_samples.tsv``.
"""

import argparse
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from piper.context_replacer import (  # noqa: E402
    _DEFAULT_CONTEXT_HIDDEN,
    _DEFAULT_CONTEXT_MODEL,
    ContextReplacerClassifier,
)
from piper.hf_cache import get_shared_hf_encoder, resolve_hf_tokenizer_path  # noqa: E402
from piper.number_modes import span_windows  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOGGER = logging.getLogger(__name__)

LABELS = ("lower", "title", "caps")
ARCHITECTURE = "caps_case_v2"
_MARKER_RE = re.compile(r"⟦([^⟧]*)⟧")
_WORD_RE = re.compile(r"[^\W\d_]+")

PROBES = [
    ("en", "USA TODAY REPORTS RECORD HEAT IN TEXAS"),
    ("en", "WHO IS YOUR FAVORITE SINGER?"),
    ("en", "THE WHO WARNS ABOUT MEASLES"),
    ("en", "UN CHIEF VISITS GAZA"),
    ("en", "ANNA KARENINA BY LEO TOLSTOY"),
    ("en", "Call the IT desk NOW, it is URGENT."),
    ("en", "Please read the PDF before Friday."),
    ("vi", "WHO KHUYẾN CÁO RỬA TAY THƯỜNG XUYÊN"),
    ("vi", "AI ĐANG GỌI ĐIỆN VẬY?"),
    ("vi", "TRÍ TUỆ NHÂN TẠO AI ĐANG BÙNG NỔ"),
    ("vi", "SỞ Y TẾ TP.HCM HỌP BÁO"),
    ("es", "EL PAÍS: LA UE Y EE. UU. NEGOCIAN"),
    ("pt", "O GLOBO: BRASIL E EUA ASSINAM ACORDO"),
    ("it", "LA REPUBBLICA: L'ONU CONDANNA L'ATTACCO"),
    ("fr", "LE MONDE : LA SNCF EN GRÈVE"),
    ("de", "DIE WELT: BMW ERHÖHT DIE PREISE"),
    ("ru", "ООН И США ОБСУДИЛИ КРИЗИС"),
    ("en", "I AM A UN VOLUNTEER"),
    ("en", "JOIN US AT THE NBA FINALS"),
    ("en", "Send the invoice ASAP, it is LATE."),
    ("vi", "NÊN THI IELTS HAY TOEIC?"),
    ("vi", "AI CŨNG MUỐN DÙNG AI"),
    ("es", "EL FMI Y EL BID ADVIERTEN A ARGENTINA"),
    ("es", "Pagué la multa de la DGT ayer."),
    ("pt", "O STJ E O TSE DECIDEM HOJE"),
    ("it", "IL TAR DEL LAZIO E L'INPS"),
    ("it", "Ho chiamato l'INAIL, è TUTTO a posto."),
]


def upper(word: str, language: str) -> str:
    if language in ("tr", "az"):
        word = word.replace("i", "İ").replace("ı", "I")
    return word.upper()


def lower(word: str, language: str) -> str:
    if language in ("tr", "az"):
        word = word.replace("I", "ı").replace("İ", "i")
    return word.lower()


def label_of(word: str) -> int:
    if len(word) == 1:  # a capital letter reads the same as Title or CAPS
        return LABELS.index("title" if word.isupper() else "lower")
    if word.isupper():
        return LABELS.index("caps")
    if word.islower():
        return LABELS.index("lower")
    if word[0].isupper() and word[1:].islower():
        return LABELS.index("title")
    raise ValueError(f"mixed-case word {word!r}: write it as it should read")


def caps_words(text: str):
    """The words the classifier decides: all capitals, 2+ letters, and a capital letter
    standing alone next to one (the Y of "UE Y EE. UU."); elsewhere a lone capital is as
    the writer meant it (I, Plan B)."""
    words = list(_WORD_RE.finditer(text))
    caps = [len(w.group(0)) >= 2 and w.group(0).isupper() for w in words]
    return [
        w
        for i, w in enumerate(words)
        if caps[i]
        or (
            len(w.group(0)) == 1
            and w.group(0).isupper()
            and ((i > 0 and caps[i - 1]) or (i + 1 < len(words) and caps[i + 1]))
        )
    ]


def parse(language: str, raw: str) -> dict:
    text, spans, labels = [], [], []
    length = cursor = 0

    def add(piece: str) -> None:
        nonlocal length
        text.append(piece)
        length += len(piece)

    for match in _MARKER_RE.finditer(raw):
        add(raw[cursor : match.start()])
        inner, at = match.group(1), 0
        for word in _WORD_RE.finditer(inner):
            add(inner[at : word.start()])
            written = upper(word.group(0), language)
            spans.append((length, length + len(written)))
            labels.append(label_of(word.group(0)))
            add(written)
            at = word.end()
        add(inner[at:])
        cursor = match.end()
    add(raw[cursor:])
    text = "".join(text)
    decided = {(w.start(), w.end()) for w in caps_words(text)}
    if decided - set(spans):
        raise ValueError(f"all-caps word outside a marker: {raw!r}")
    kept = [(span, label) for span, label in zip(spans, labels) if span in decided]
    return {
        "language": language,
        "text": text,
        "spans": [span for span, _ in kept],
        "labels": [label for _, label in kept],
        "raw": raw,
    }


def load(path: Path) -> list[dict]:
    return [
        parse(*line.split("\t", 1))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def stats(samples: list[dict]) -> None:
    per_language = defaultdict(Counter)
    for sample in samples:
        row = per_language[sample["language"]]
        row["lines"] += 1
        row["whole-caps lines"] += all(w.isupper() for w in _WORD_RE.findall(sample["text"]))
        for label in sample["labels"]:
            row[LABELS[label]] += 1
    columns = ("lines", "whole-caps lines", *LABELS)
    print(f"{'':4s}" + "".join(f"{c:>17s}" for c in columns))
    total = Counter()
    for language, row in per_language.items():
        total.update(row)
        print(f"{language:4s}" + "".join(f"{row[c]:17d}" for c in columns))
    print(f"{'all':4s}" + "".join(f"{total[c]:17d}" for c in columns))


def lowered_view(text: str, spans, language: str):
    """The text with the decided words lower-cased, and their spans in it."""
    out, new_spans, cursor, length = [], [], 0, 0
    for a, b in spans:
        out.append(text[cursor:a])
        length += a - cursor
        word = lower(text[a:b], language)
        new_spans.append((length, length + len(word)))
        out.append(word)
        length += len(word)
        cursor = b
    out.append(text[cursor:])
    return "".join(out), new_spans


@torch.no_grad()
def two_view_features(tokenizer, bert, device, text: str, spans, language: str):
    """Per span: (hidden [tokens, 2 * H], attention, word mask). Tokens of the written view
    fill the first H channels, tokens of the lower-cased view the last H."""
    if not spans:
        return []
    views = []
    for view_text, view_spans in ((text, spans), lowered_view(text, spans, language)):
        windows = span_windows(tokenizer, view_text, view_spans)
        hidden = bert(
            input_ids=windows.input_ids.to(device),
            attention_mask=windows.attention_mask.to(device),
        ).last_hidden_state.cpu()
        views.append((windows, hidden))
    (w1, h1), (w2, h2) = views
    size = h1.size(-1)
    rows = {}
    features = []
    for i, (r1, r2) in enumerate(zip(w1.window_index.tolist(), w2.window_index.tolist())):
        if (r1, r2) not in rows:
            hidden = torch.zeros(h1.size(1) + h2.size(1), 2 * size)
            hidden[: h1.size(1), :size] = h1[r1]
            hidden[h1.size(1) :, size:] = h2[r2]
            rows[(r1, r2)] = (hidden, torch.cat([w1.attention_mask[r1], w2.attention_mask[r2]]))
        hidden, attention = rows[(r1, r2)]
        features.append((hidden, attention, torch.cat([w1.word_token_mask[i], w2.word_token_mask[i]])))
    return features


def encode(samples: list[dict], tokenizer, bert, device) -> None:
    for sample in samples:
        features = two_view_features(tokenizer, bert, device, sample["text"], sample["spans"], sample["language"])
        sample["features"] = [(*f, label) for f, label in zip(features, sample["labels"])]


def collate(features: list[tuple]) -> tuple[torch.Tensor, ...]:
    length = max(hidden.size(0) for hidden, *_ in features)
    hidden = torch.zeros(len(features), length, features[0][0].size(-1))
    attention = torch.zeros(len(features), length, dtype=torch.bool)
    words = torch.zeros(len(features), length, dtype=torch.bool)
    for i, (h, a, w, _) in enumerate(features):
        hidden[i, : h.size(0)] = h
        attention[i, : a.size(0)] = a
        words[i, : w.size(0)] = w
    return hidden, attention, words, torch.tensor([label for *_, label in features])


def run_epoch(model, features, device, optimizer=None, batch_size=32):
    criterion = nn.CrossEntropyLoss()
    model.train(optimizer is not None)
    if optimizer is not None:
        features = random.sample(features, len(features))
    total_loss, predictions = 0.0, []
    for start in range(0, len(features), batch_size):
        hidden, attention, words, labels = (t.to(device) for t in collate(features[start : start + batch_size]))
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(hidden, attention, words)
            loss = criterion(logits, labels)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += loss.item() * labels.size(0)
        predictions.extend(logits.argmax(dim=-1).tolist())
    return total_loss / len(features), predictions


def fit(features, epochs, lr, device):
    model = ContextReplacerClassifier(2 * _DEFAULT_CONTEXT_HIDDEN, num_labels=len(LABELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    averaged = torch.optim.swa_utils.AveragedModel(model)
    for epoch in range(epochs):
        run_epoch(model, features, device, optimizer)
        if epoch >= epochs // 2:
            averaged.update_parameters(model)
    return averaged.module


@torch.no_grad()
def predict(models, features, device, batch_size=256):
    """Mean of the heads' probabilities, argmax."""
    out = []
    for start in range(0, len(features), batch_size):
        hidden, attention, words, _ = (t.to(device) for t in collate(features[start : start + batch_size]))
        probs = 0
        for model in models:
            model.eval()
            probs = probs + model(hidden, attention, words).softmax(-1)
        out.extend(probs.argmax(-1).tolist())
    return out


def fit_heads(features, args, device):
    return [fit(features, args.epochs, args.lr, device) for _ in range(args.heads)]


def report(samples: list[dict], predictions: list[int]) -> float:
    caps = LABELS.index("caps")
    rows = [(s, i) for s in samples for i in range(len(s["labels"]))]
    per_language = defaultdict(Counter)
    errors = []
    for (sample, i), predicted in zip(rows, predictions):
        gold = sample["labels"][i]
        for key in (sample["language"], "all"):
            row = per_language[key]
            row["n"] += 1
            row["exact"] += predicted == gold
            row["caps_ok"] += (predicted == caps) == (gold == caps)
        if predicted != gold:
            a, b = sample["spans"][i]
            mark = "  CAPS" if (predicted == caps) != (gold == caps) else ""
            errors.append(
                f"  [{sample['language']}] {sample['text'][:a]}⟦{sample['text'][a:b]}⟧{sample['text'][b:]}"
                f"  gold={LABELS[gold]} predicted={LABELS[predicted]}{mark}"
            )
    print(f"\nCross-validated, per word: {'words':>6s} {'3-way':>6s} {'CAPS vs not':>12s}")
    for key in ["all", *sorted(k for k in per_language if k != "all")]:
        r = per_language[key]
        print(f"  {key:24s} {r['n']:6d} {r['exact'] / r['n']:6.3f} {r['caps_ok'] / r['n']:12.3f}")
    print(f"\nHeld-out errors ({len(errors)}; CAPS = an acronym lost or a word kept in capitals):")
    print("\n".join(errors))
    return per_language["all"]["exact"] / per_language["all"]["n"]


def apply(text: str, language: str, labels: list[int], spans) -> str:
    out, cursor = [], 0
    for (a, b), label in zip(spans, labels):
        word = text[a:b]
        lowered = lower(word, language)
        out.append(text[cursor:a])
        out.append({"caps": word, "lower": lowered, "title": word[0] + lowered[1:]}[LABELS[label]])
        cursor = b
    return "".join(out) + text[cursor:]


@torch.no_grad()
def probe(models, tokenizer, bert, device) -> None:
    print("\nProbes (not in the training lines):")
    for language, text in PROBES:
        spans = [(w.start(), w.end()) for w in caps_words(text)]
        sample = {"text": text, "spans": spans, "labels": [0] * len(spans), "language": language}
        encode([sample], tokenizer, bert, device)
        predictions = predict(models, sample["features"], device)
        print(f"  [{language}] {text}\n       -> {apply(text, language, predictions, spans)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("scripts/caps_case_samples.tsv"))
    parser.add_argument("--output", type=Path, default=Path("local/exp/caps-case/caps.pt"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--heads", type=int, default=3, help="Heads trained on different seeds, probabilities averaged")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats", action="store_true", help="Only check the samples and print label counts")
    args = parser.parse_args()

    samples = load(args.data)
    stats(samples)
    if args.stats:
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(resolve_hf_tokenizer_path(_DEFAULT_CONTEXT_MODEL), use_fast=True)
    bert = get_shared_hf_encoder(_DEFAULT_CONTEXT_MODEL, device=device, dtype=torch.float32, local_files_only=True)
    encode(samples, tokenizer, bert, device)

    by_language = defaultdict(list)
    for i, sample in enumerate(samples):
        by_language[sample["language"]].append(i)
    fold_of = {}
    for indices in by_language.values():
        random.shuffle(indices)
        for n, i in enumerate(indices):
            fold_of[i] = n % args.folds
    held_order, predictions = [], []
    for fold in range(args.folds):
        held = [i for i in range(len(samples)) if fold_of[i] == fold]
        train = [f for i in range(len(samples)) if fold_of[i] != fold for f in samples[i]["features"]]
        models = fit_heads(train, args, device)
        fold_predictions = predict(models, [f for i in held for f in samples[i]["features"]], device)
        held_order.extend(held)
        predictions.extend(fold_predictions)
        _LOGGER.info("fold %d: %d held-out lines", fold + 1, len(held))
    accuracy = report([samples[i] for i in held_order], predictions)

    torch.manual_seed(args.seed)
    models = fit_heads([f for s in samples for f in s["features"]], args, device)
    probe(models, tokenizer, bert, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dicts": [model.state_dict() for model in models],
            "labels": list(LABELS),
            "architecture": ARCHITECTURE,
            "context_model_name": _DEFAULT_CONTEXT_MODEL,
            "context_hidden_size": 2 * _DEFAULT_CONTEXT_HIDDEN,
            "epochs": args.epochs,
            "cross_validated_accuracy": accuracy,
        },
        args.output,
    )
    _LOGGER.info("Saved %s (all %d lines, %d epochs)", args.output, len(samples), args.epochs)


if __name__ == "__main__":
    main()
