"""The VoxCPM text front end: case and slash readings applied to the spoken text."""

import pytest

from src.piper.semantic_classifier import DEFAULT_CHECKPOINT, caps_spans, slash_spans
from src.text_norm.spoken import verbalize_in_context, verbalize_spoken_text
from src.text_norm.spoken.front_end import _rewrite


def _spans(finder, text, *labels):
    spans = finder(text)
    assert len(spans) == len(labels), [text[a:b] for a, b in spans]
    return [(a, b, label) for (a, b), label in zip(spans, labels)]


@pytest.mark.parametrize(
    "language, text, caps, slashes, spoken",
    [
        ("en", "STOP RIGHT THERE, NASA said.", ("lower", "lower", "lower", "caps"), (),
         "stop right there, NASA said."),
        ("en", "PARIS is lovely.", ("title",), (), "Paris is lovely."),
        ("tr", "IŞIK geldi.", ("title",), (), "Işık geldi."),
        ("en", "Ask him/her first.", (), ("comma",), "Ask him, her first."),
        ("en", "We loved AC/DC.", ("caps", "caps"), ("join",), "We loved AC DC."),
        ("vi", "Giá 20 nghìn/kg.", (), ("per",), "Giá 20 nghìn một ki lô gam."),
        ("en", "Run /usr/bin/env now.", (), ("slash",), "Run /usr/bin/env now."),
        # No per word for the language: the slash stays.
        ("ja", "1回/日", (), ("per",), "1回/日"),
    ],
)
def test_rewrite_applies_the_readings(language, text, caps, slashes, spoken):
    assert _rewrite(text, text, language, _spans(caps_spans, text, *caps), _spans(slash_spans, text, *slashes)) == spoken


def test_rewrite_only_touches_what_the_number_reader_kept():
    text = "It goes 60 km/h, $5/month."
    reader = verbalize_spoken_text(text, "en", lambda _text, spans: ["cardinal"] * len(spans))
    slashes = _spans(slash_spans, text, "per", "per")
    out = _rewrite(reader, text, "en", [], slashes)
    assert "kilometers per hour" in out and out.count(" per ") == 2 and "/" not in out


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(), reason="No trained semantic classifier")
@pytest.mark.parametrize(
    "language, text, spoken",
    [
        ("en", "NASA launched it in 1969.", "NASA launched it in nineteen sixty-nine."),
        ("en", "I SAID NO and walked off.", "I said no and walked off."),
        ("en", "Each applicant must sign his/her own form.", "Each applicant must sign his, her own form."),
        ("en", "The gym costs $30/week after the trial.", "The gym costs thirty dollars per week after the trial."),
        ("en", "Open the settings in ~/.config/mpv first.", "Open the settings in ~/.config/mpv first."),
        ("de", "Das Fahrrad kostet 9 Euro/Tag.", "Das Fahrrad kostet neun Euro pro Tag."),
        ("en", "Apples cost $3/kg here.", "Apples cost three dollars per kilogram here."),
        ("vi", "Chào anh/chị, giá 30.000 đồng/kg, lãi suất 5%/năm.",
         "Chào anh, chị, giá ba mươi nghìn đồng một ki lô gam, lãi suất năm phần trăm một năm."),
        ("vi", "Gói 4 GB/tháng.", "Gói bốn ghi ga bai một tháng."),
    ],
)
def test_front_end_in_context(language, text, spoken):
    from src.piper.semantic_classifier import get_semantic_classifier

    assert verbalize_in_context([(text, language)], get_semantic_classifier(device="cpu")) == [spoken]
