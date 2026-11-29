"""Train the semantic classifier (piper.semantic_classifier): every facet, one model.

Facets and their hand-written samples (``scripts/semantic_samples/``, format in each file's header):
number (numbers.tsv), caps (caps.tsv), slash (slash.tsv), roman (roman.tsv), replacement (replacement.tsv).

The frozen multilingual DistilBERT encodes every sample once, in both views (as written, and with
its all-caps words lower-cased); only the head trains, on every facet at once, and its weights
are averaged over the second half of training. Number lines also train as copies with resampled
numbers, so the frame decides the mode. 5-fold cross-validation (stratified by facet and language,
each line held out once, a number line without its copies) scores that procedure per facet; the
heads then retrain on every line. Seven heads (different seeds) average their probabilities.

Usage:
    uv run python scripts/train_semantic_classifier.py --device cuda:0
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

from piper.hf_cache import get_shared_hf_encoder, resolve_hf_tokenizer_path  # noqa: E402
from piper.semantic_classifier import (  # noqa: E402
    ARCHITECTURE,
    CONTEXT_HIDDEN,
    CONTEXT_MODEL,
    FACET_NAMES,
    FACETS,
    LABELS,
    SemanticClassifier,
    caps_spans,
    encode_spans,
    label_id,
    lower,
    number_spans,
    roman_spans,
    slash_spans,
    stack_features,
    upper,
)
from text_norm.spoken import verbalize_spoken_text  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOGGER = logging.getLogger(__name__)

SAMPLES = Path("scripts/semantic_samples")

# Never trained on: scored after the final fit (grep the sample files before adding one). Caps: the
# reading (or readings) it should give; slash, roman: the label of each slash run or numeral.
PROBES = {
    "caps": [
        ("en", "USA TODAY REPORTS RECORD HEAT IN TEXAS", "USA Today reports record heat in Texas"),
        ("en", "WHO IS YOUR FAVORITE SINGER?", "Who is your favorite singer?"),
        ("en", "THE WHO WARNS ABOUT MEASLES", "The WHO warns about measles"),
        ("en", "UN CHIEF VISITS GAZA", "UN chief visits Gaza"),
        ("en", "ANNA KARENINA BY LEO TOLSTOY", "Anna Karenina by Leo Tolstoy"),
        ("en", "Call the IT desk NOW, it is URGENT.", "Call the IT desk now, it is urgent."),
        ("en", "Please read the PDF before Friday.", "Please read the PDF before Friday."),
        ("vi", "WHO KHUYẾN CÁO RỬA TAY THƯỜNG XUYÊN", "WHO khuyến cáo rửa tay thường xuyên"),
        ("vi", "AI ĐANG GỌI ĐIỆN VẬY?", "Ai đang gọi điện vậy?"),
        ("vi", "TRÍ TUỆ NHÂN TẠO AI ĐANG BÙNG NỔ", "Trí tuệ nhân tạo AI đang bùng nổ"),
        ("vi", "SỞ Y TẾ TP.HCM HỌP BÁO", ("Sở Y tế TP.HCM họp báo", "Sở y tế TP.HCM họp báo")),
        ("es", "EL PAÍS: LA UE Y EE. UU. NEGOCIAN", "El País: la UE y EE. UU. negocian"),
        ("pt", "O GLOBO: BRASIL E EUA ASSINAM ACORDO", "O Globo: Brasil e EUA assinam acordo"),
        ("it", "LA REPUBBLICA: L'ONU CONDANNA L'ATTACCO", "La Repubblica: l'ONU condanna l'attacco"),
        ("fr", "LE MONDE : LA SNCF EN GRÈVE", "Le Monde : la SNCF en grève"),
        ("de", "DIE WELT: BMW ERHÖHT DIE PREISE", "Die Welt: BMW erhöht die Preise"),
        ("ru", "ООН И США ОБСУДИЛИ КРИЗИС", "ООН и США обсудили кризис"),
        ("en", "I AM A UN VOLUNTEER", "I am a UN volunteer"),
        ("en", "JOIN US AT THE NBA FINALS", ("Join us at the NBA finals", "Join us at the NBA Finals")),
        ("en", "Send the invoice ASAP, it is LATE.", "Send the invoice ASAP, it is late."),
        ("vi", "NÊN THI IELTS HAY TOEIC?", "Nên thi IELTS hay TOEIC?"),
        ("vi", "AI CŨNG MUỐN DÙNG AI", "Ai cũng muốn dùng AI"),
        ("vi", "Hôm nay ai cũng bàn về AI ở văn phòng", "Hôm nay ai cũng bàn về AI ở văn phòng"),
        ("en", "Ask anyone at NASA about it", "Ask anyone at NASA about it"),
        ("es", "EL FMI Y EL BID ADVIERTEN A ARGENTINA", "El FMI y el BID advierten a Argentina"),
        ("es", "Pagué la multa de la DGT ayer.", "Pagué la multa de la DGT ayer."),
        ("pt", "O STJ E O TSE DECIDEM HOJE", "O STJ e o TSE decidem hoje"),
        ("it", "IL TAR DEL LAZIO E L'INPS", "Il TAR del Lazio e l'INPS"),
        ("it", "Ho chiamato l'INAIL, è TUTTO a posto.", "Ho chiamato l'INAIL, è tutto a posto."),
    ],
    "slash": [
        ("en", "The gym costs $30/week after the trial.", ("per",)),
        ("en", "Open the settings in ~/.config/mpv first.", ("slash",)),
        ("en", "We booked the Leeds/York train for June.", ("join",)),
        ("en", "Each applicant must sign his/her own form.", ("comma",)),
        ("vi", "Rau muống hôm nay bán 15 nghìn đồng/bó.", ("per",)),
        ("vi", "Anh/chị vui lòng xuất trình giấy tờ.", ("comma",)),
        ("de", "Das Fahrrad kostet 9 Euro/Tag.", ("per",)),
        ("fr", "Le trajet Bordeaux/Toulouse dure deux heures.", ("join",)),
        ("es", "Más recetas en midominio.es/postres cada semana.", ("slash",)),
    ],
    "roman": [
        ("en", "I hope chapter III is shorter than this one.", ("keep", "cardinal")),
        ("en", "King Louis XV loved hunting.", ("regnal",)),
        ("en", "Mary II ruled together with William III.", ("regnal_f", "regnal")),
        ("en", "Rambo III was filmed in Israel.", ("cardinal",)),
        ("en", "The building dates from MDCCCLXV.", ("year",)),
        ("en", "Get a size L, the M is too tight.", ("keep", "keep")),
        ("en", "World War III would end us all, I fear.", ("cardinal", "keep")),
        ("en", "After lunch the kids learned the letter V.", ("keep",)),
        ("vi", "Hội nghị lần thứ V của Ban Chấp hành Trung ương.", ("cardinal",)),
        ("vi", "Vua Henri IV bị ám sát năm 1610.", ("regnal",)),
        ("vi", "Văn hóa thế kỷ XVIII để lại nhiều di sản.", ("cardinal",)),
        ("fr", "Le pape Pie XII a été élu en 1939.", ("regnal",)),
        ("fr", "Il travaille dans le VIIe arrondissement.", ("ordinal",)),
        ("de", "Kaiser Wilhelm I. wurde 1871 gekrönt.", ("regnal",)),
        ("de", "Im XVIII. Jahrhundert entstand das Schloss.", ("ordinal",)),
        ("es", "Felipe V llegó a España en 1701.", ("regnal",)),
        ("es", "Fue construido en el siglo XVI.", ("cardinal",)),
        ("it", "Papa Pio XII fu eletto nel 1939.", ("regnal",)),
        ("it", "I bambini giocano nel parco.", ("keep",)),
        ("pt", "A obra é do século XIX.", ("cardinal",)),
        ("zh", "路易XVI被送上断头台。", ("regnal",)),
    ],
}


def load_lines(path: Path) -> list[tuple[str, str]]:
    return [
        tuple(line.split("\t", 1))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def sample(facet: str, language: str, text: str, spans, labels, raw: str) -> dict:
    return {"facet": facet, "language": language, "text": text, "spans": spans, "labels": labels, "raw": raw}


def unmark(raw: str, marker: re.Pattern):
    """The text without markers, and (start, end, inner, code) of each marker in it."""
    text, marks, cursor, length = [], [], 0, 0
    for match in marker.finditer(raw):
        text.append(raw[cursor : match.start()])
        length += match.start() - cursor
        inner = match.group(1)
        marks.append((length, length + len(inner), inner, match.group(2) if marker.groups > 1 else None))
        text.append(inner)
        length += len(inner)
        cursor = match.end()
    text.append(raw[cursor:])
    return "".join(text), marks


# --------------------------------------------------------------------------- number

_NUMBER_RE = re.compile(r"⟦([^⟧]*?):([CYOD])⟧")
_NUMBER_CODES = {"C": "cardinal", "Y": "year", "O": "ordinal", "D": "digits"}


def parse_number(language: str, raw: str) -> dict:
    text, marks = unmark(raw, _NUMBER_RE)
    spans, labels = [], []
    for start, end, _, code in marks:
        for a, b in number_spans(text[start:end]):
            spans.append((start + a, start + b))
            labels.append(_NUMBER_CODES[code])
    return sample("number", language, text, spans, labels, raw)


def resample(raw: str, rng: random.Random) -> str:
    """The same line with fresh numbers of the same shape, so the frame decides the mode.

    Codes get random digits, 4-digit years a random year (ascending inside one marker), counts
    of 3+ digits a random count (4-digit ones mostly year-like); small numbers and zero-led runs
    stay.
    """

    def marker(match: re.Match) -> str:
        code, inner = match.group(2), match.group(1)
        years = iter(sorted(rng.randint(1800, 2039) for _ in re.finditer(r"\d{4}", inner)))

        def number(digits: re.Match) -> str:
            run = digits.group(0)
            if run.startswith("0") and code != "D":
                return run
            if code == "D":
                first = "0" if run.startswith("0") else str(rng.randint(1, 9))
                return first + "".join(str(rng.randint(0, 9)) for _ in run[1:])
            if code == "Y" and len(run) == 4:
                return str(next(years))
            if code == "C" and len(run) == 4 and rng.random() < 0.7:
                return str(rng.randint(1000, 2099))
            if code == "C" and len(run) >= 3:
                return str(rng.randint(10 ** (len(run) - 1), 10 ** len(run) - 1))
            return run

        return "⟦" + re.sub(r"\d+", number, inner) + f":{code}⟧"

    return _NUMBER_RE.sub(marker, raw)


def spoken(item: dict, labels: list[str]) -> str:
    """A number sample read with these modes (spans the engine finds on its own read as cardinals)."""
    modes = dict(zip(item["spans"], labels))
    return verbalize_spoken_text(
        item["text"], item["language"], lambda _, spans, _sources: [modes.get(span, "cardinal") for span in spans]
    )


# --------------------------------------------------------------------------- caps

_CAPS_RE = re.compile(r"⟦([^⟧]*)⟧")
_WORD_RE = re.compile(r"[^\W\d_]+")


def caps_label(word: str) -> str:
    if len(word) == 1:  # a capital letter reads the same as Title or CAPS
        return "title" if word.isupper() else "lower"
    if word.isupper():
        return "caps"
    if word.islower():
        return "lower"
    if word[0].isupper() and word[1:].islower():
        return "title"
    raise ValueError(f"mixed-case word {word!r}: write it as it should read")


def parse_caps(language: str, raw: str) -> dict:
    """Marked words are written in their reading case and upper-cased here."""
    text, spans, labels = [], [], []
    length = cursor = 0

    def add(piece: str) -> None:
        nonlocal length
        text.append(piece)
        length += len(piece)

    for match in _CAPS_RE.finditer(raw):
        add(raw[cursor : match.start()])
        inner, at = match.group(1), 0
        for word in _WORD_RE.finditer(inner):
            add(inner[at : word.start()])
            written = upper(word.group(0), language)
            spans.append((length, length + len(written)))
            labels.append(caps_label(word.group(0)))
            add(written)
            at = word.end()
        add(inner[at:])
        cursor = match.end()
    add(raw[cursor:])
    text = "".join(text)
    decided = set(caps_spans(text))
    if decided - set(spans):
        raise ValueError(f"all-caps word outside a marker: {raw!r}")
    kept = [(span, label) for span, label in zip(spans, labels) if span in decided]
    return sample("caps", language, text, [s for s, _ in kept], [label for _, label in kept], raw)


def apply_caps(text: str, language: str, spans, labels) -> str:
    out, cursor = [], 0
    for (a, b), label in zip(spans, labels):
        word = text[a:b]
        lowered = lower(word, language)
        out += [text[cursor:a], {"caps": word, "lower": lowered, "title": word[0] + lowered[1:]}[label]]
        cursor = b
    return "".join(out) + text[cursor:]


# --------------------------------------------------------------------------- slash, replacement

_SLASH_RE = re.compile(r"⟦([^⟧]*?):([CJPS])⟧")
_SLASH_CODES = {"C": "comma", "J": "join", "P": "per", "S": "slash"}


def parse_slash(language: str, raw: str) -> dict:
    """Every run the finder decides lies in a marker, one per marker."""
    text, marks = unmark(raw, _SLASH_RE)
    spans, labels = [], []
    found = slash_spans(text)
    for start, end, inner, code in marks:
        inside = [(a, b) for a, b in found if start <= a and b <= end]
        if len(inside) != 1:
            raise ValueError(f"marker {inner!r} holds {len(inside)} slash runs: {raw!r}")
        spans.append(inside[0])
        labels.append(_SLASH_CODES[code])
    if set(found) - set(spans):
        raise ValueError(f"slash run outside a marker: {raw!r}")
    return sample("slash", language, text, spans, labels, raw)


_ROMAN_RE = re.compile(r"⟦([^⟧]*?):([KCORFY])⟧")
_ROMAN_CODES = {"K": "keep", "C": "cardinal", "O": "ordinal", "R": "regnal", "F": "regnal_f", "Y": "year"}


def parse_roman(language: str, raw: str) -> dict:
    """Every numeral the finder decides lies in a marker, one per marker."""
    text, marks = unmark(raw, _ROMAN_RE)
    spans, labels = [], []
    found = roman_spans(text, language)
    for start, end, inner, code in marks:
        inside = [(a, b) for a, b in found if start <= a and b <= end]
        if len(inside) != 1:
            raise ValueError(f"marker {inner!r} holds {len(inside)} numerals: {raw!r}")
        spans.append(inside[0])
        labels.append(_ROMAN_CODES[code])
    if set(found) - set(spans):
        raise ValueError(f"numeral outside a marker: {raw!r}")
    return sample("roman", language, text, spans, labels, raw)


_REPLACEMENT_RE = re.compile(r"⟦([^⟧]*?):([RK])⟧")


def parse_replacement(language: str, raw: str) -> dict:
    text, marks = unmark(raw, _REPLACEMENT_RE)
    return sample(
        "replacement",
        language,
        text,
        [(start, end) for start, end, _, _ in marks],
        ["replace" if code == "R" else "keep" for *_, code in marks],
        raw,
    )


PARSERS = {
    "number": parse_number,
    "caps": parse_caps,
    "slash": parse_slash,
    "roman": parse_roman,
    "replacement": parse_replacement,
}
FILES = {
    "number": "numbers.tsv",
    "caps": "caps.tsv",
    "slash": "slash.tsv",
    "roman": "roman.tsv",
    "replacement": "replacement.tsv",
}


# --------------------------------------------------------------------------- training


def encode(items: list[dict], tokenizer, bert, device) -> None:
    """Attach (SpanFeatures, facet id, label id) per span; hidden states stay on the device in fp16."""
    features = encode_spans(
        tokenizer,
        bert,
        device,
        [(item["text"], item["language"], item["spans"]) for item in items],
        store_dtype=torch.float16,
    )
    for item, item_features in zip(items, features):
        facet = FACET_NAMES.index(item["facet"])
        item["features"] = [
            (f, facet, label_id(item["facet"], label)) for f, label in zip(item_features, item["labels"])
        ]


def batches(features, device, batch_size):
    for start in range(0, len(features), batch_size):
        chunk = features[start : start + batch_size]
        hidden, attention, words = stack_features([f for f, *_ in chunk], device)
        facets = torch.tensor([facet for _, facet, _ in chunk], device=device)
        labels = torch.tensor([label for *_, label in chunk], device=device)
        yield hidden, attention, words, facets, labels


def fit(features, epochs, lr, device, batch_size=32):
    """A fresh head, its weights averaged over the second half of training."""
    model = SemanticClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    averaged = torch.optim.swa_utils.AveragedModel(model)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        for hidden, attention, words, facets, labels in batches(random.sample(features, len(features)), device, batch_size):
            loss = criterion(model(hidden, attention, words, facets), labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if epoch >= epochs // 2:
            averaged.update_parameters(model)
    return averaged.module


@torch.no_grad()
def predict(models, features, device) -> list[str]:
    """Mean of the heads' probabilities, argmax."""
    for model in models:
        model.eval()
    out = []
    for hidden, attention, words, facets, _ in batches(features, device, 256):
        probs = sum(model(hidden, attention, words, facets).softmax(-1) for model in models)
        out.extend(LABELS[i] for i in probs.argmax(-1).tolist())
    return out


def fit_heads(features, args, device):
    return [fit(features, args.epochs, args.lr, device) for _ in range(args.heads)]


# --------------------------------------------------------------------------- reports


def report(items: list[dict], predictions: list[str]) -> dict:
    """Per-facet cross-validated accuracy, per language, confusion and errors; returns the accuracies."""
    rows = defaultdict(list)  # facet -> (item, span index, predicted)
    cursor = 0
    for item in items:
        for i in range(len(item["labels"])):
            rows[item["facet"]].append((item, i, predictions[cursor]))
            cursor += 1
    accuracies = {}
    for facet in FACET_NAMES:
        labels = FACETS[facet]
        per_language = defaultdict(Counter)
        confusion = Counter()
        errors = []
        for item, i, predicted in rows[facet]:
            gold = item["labels"][i]
            for key in (item["language"], "all"):
                row = per_language[key]
                row["n"] += 1
                row["exact"] += predicted == gold
                if facet == "caps":
                    row["caps_ok"] += (predicted == "caps") == (gold == "caps")
            confusion[gold, predicted] += 1
            if predicted == gold:
                continue
            a, b = item["spans"][i]
            note = ""
            if facet == "number":
                swapped = list(item["labels"])
                swapped[i] = predicted
                same = spoken(item, swapped) == spoken(item, item["labels"])
                per_language["all"]["audible"] += not same
                note = "  (same words)" if same else ""
            elif facet == "caps" and (predicted == "caps") != (gold == "caps"):
                note = "  CAPS"
            errors.append(
                f"  [{item['language']}] {item['text'][:a]}⟦{item['text'][a:b]}⟧{item['text'][b:]}"
                f"  gold={gold} predicted={predicted}{note}"
            )
        total = per_language["all"]
        if not total["n"]:
            continue
        accuracies[facet] = total["exact"] / total["n"]
        extra = {
            "number": f", errors that change the words: {total['audible']}",
            "caps": f", CAPS vs not {total['caps_ok'] / total['n']:.3f}",
        }.get(facet, "")
        print(f"\n=== {facet}: cross-validated {total['exact']}/{total['n']} = {accuracies[facet]:.3f}{extra}")
        for key in sorted(k for k in per_language if k != "all"):
            row = per_language[key]
            print(f"  {key:4s} {row['exact']:4d}/{row['n']:4d} = {row['exact'] / row['n']:.3f}")
        print("  confusion (rows gold, columns predicted):")
        print("  " + " " * 10 + "".join(f"{label:>10s}" for label in labels))
        for gold in labels:
            print(f"  {gold:>10s}" + "".join(f"{confusion[gold, p]:10d}" for p in labels))
        print(f"  held-out errors ({len(errors)}):" if errors else "  no held-out errors")
        print("\n".join(errors))
    return accuracies


@torch.no_grad()
def probe(models, tokenizer, bert, device) -> None:
    """Score the probes: caps lines read right (and words read as letters exactly when they
    should be), slash runs and Roman numerals labelled right."""
    print("\nProbes (not in the samples):")
    finders = {"caps": lambda text, _: caps_spans(text), "slash": lambda text, _: slash_spans(text), "roman": roman_spans}
    for facet, probes in PROBES.items():
        items = []
        for language, text, _ in probes:
            spans = finders[facet](text, language)
            items.append(sample(facet, language, text, spans, [FACETS[facet][0]] * len(spans), text))
        encode(items, tokenizer, bert, device)
        predictions = iter(predict(models, [f for item in items for f in item["features"]], device))
        right = letters = 0
        for item, (*_, gold) in zip(items, probes):
            labels = [next(predictions) for _ in item["spans"]]
            if facet == "caps":
                golds = (gold,) if isinstance(gold, str) else gold
                shown = apply_caps(item["text"], item["language"], item["spans"], labels)
                ok = shown in golds
                spoken_ok = [w.isupper() and len(w) > 1 for w in _WORD_RE.findall(shown)] == [
                    w.isupper() and len(w) > 1 for w in _WORD_RE.findall(golds[0])
                ]
                letters += spoken_ok
                mark = "ok" if ok else ("~ " if spoken_ok else "XX")
            else:
                shown = "  ".join(f"{item['text'][a:b]}={label}" for (a, b), label in zip(item["spans"], labels))
                ok = tuple(labels) == gold
                mark = "ok" if ok else "XX"
            right += ok
            print(f"  {mark} [{item['language']}] {item['text']}\n          -> {shown}")
        extra = f", acronyms right {letters}/{len(items)}" if facet == "caps" else ""
        print(f"  {facet} probes: {right}/{len(items)} right{extra}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, default=SAMPLES)
    parser.add_argument("--output", type=Path, default=Path("data/semantic-classifier/best.pt"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--heads", type=int, default=7, help="Heads trained on different seeds, probabilities averaged")
    parser.add_argument("--variants", type=int, default=4, help="Resampled copies of each number line")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats", action="store_true", help="Only check the samples and print span counts")
    parser.add_argument("--facets", nargs="+", default=FACET_NAMES, help="Train on these facets only (experiments)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    lines = [(facet, language, raw) for facet in args.facets for language, raw in load_lines(args.samples / FILES[facet])]
    originals = [PARSERS[facet](language, raw) for facet, language, raw in lines]
    variants = [
        [parse_number(language, resample(raw, rng)) for _ in range(args.variants)] if facet == "number" else []
        for facet, language, raw in lines
    ]
    counts = defaultdict(Counter)
    for item in originals:
        counts[item["facet"]]["lines"] += 1
        counts[item["facet"]].update(item["labels"])
    for facet in FACET_NAMES:
        print(f"{facet:12s} " + "  ".join(f"{key} {n}" for key, n in counts[facet].items()))
    if args.stats:
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(resolve_hf_tokenizer_path(CONTEXT_MODEL), use_fast=True)
    bert = get_shared_hf_encoder(CONTEXT_MODEL, device=device, dtype=torch.float32, local_files_only=True)
    encode(originals + [v for line in variants for v in line], tokenizer, bert, device)
    _LOGGER.info("encoded %d texts", len(originals) + sum(map(len, variants)))

    def features(indices, with_variants=True):
        return [
            f
            for i in indices
            for item in ((originals[i], *variants[i]) if with_variants else (originals[i],))
            for f in item["features"]
        ]

    strata = defaultdict(list)
    for i, (facet, language, _) in enumerate(lines):
        strata[facet, language].append(i)
    fold_of = {}
    offset = 0
    for indices in strata.values():
        random.shuffle(indices)
        for n, i in enumerate(indices):
            fold_of[i] = (n + offset) % max(args.folds, 1)  # small strata spread over folds
        offset += len(indices)
    held_order, predictions = [], []
    for fold in range(args.folds):
        held = [i for i in range(len(lines)) if fold_of[i] == fold]
        train = [i for i in range(len(lines)) if fold_of[i] != fold]
        models = fit_heads(features(train), args, device)
        predictions.extend(predict(models, features(held, with_variants=False), device))
        held_order.extend(held)
        _LOGGER.info("fold %d: %d held-out lines", fold + 1, len(held))
    accuracies = report([originals[i] for i in held_order], predictions) if args.folds else {}

    torch.manual_seed(args.seed)
    models = fit_heads(features(range(len(lines))), args, device)
    probe(models, tokenizer, bert, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dicts": [{k: v.cpu() for k, v in model.state_dict().items()} for model in models],
            "facets": {name: list(labels) for name, labels in FACETS.items()},
            "architecture": ARCHITECTURE,
            "context_model_name": CONTEXT_MODEL,
            "context_hidden_size": 2 * CONTEXT_HIDDEN,
            "epochs": args.epochs,
            "cross_validated_accuracy": accuracies,
        },
        args.output,
    )
    _LOGGER.info("Saved %s (all %d lines, %d epochs)", args.output, len(lines), args.epochs)


if __name__ == "__main__":
    main()
