"""The VoxCPM text front end: case and slash readings applied to the spoken text."""

import pytest

from src.piper.semantic_classifier import DEFAULT_CHECKPOINT, caps_spans, slash_spans
from src.text_norm.spoken import verbalize_in_context
from src.text_norm.spoken.engine import verbalize_spoken_traced
from src.text_norm.spoken.front_end import _rewrite
from src.text_norm.spoken.traced import Traced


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
    assert _rewrite(Traced(text), text, language, _spans(caps_spans, text, *caps), _spans(slash_spans, text, *slashes)) == spoken


def test_rewrite_only_touches_what_the_number_reader_kept():
    text = "It goes 60 km/h, $5/month."
    reader = verbalize_spoken_traced(text, "en", lambda _text, spans, _sources: ["cardinal"] * len(spans))
    slashes = _spans(slash_spans, text, "per", "per")
    out = _rewrite(reader, text, "en", [], slashes)
    assert "kilometers per hour" in out and out.count(" per ") == 2 and "/" not in out


def test_rewrite_finds_a_slash_between_two_rewrites():
    # The slash of kg/cm2 sits between two rewritten units; m2's "m" must not land on "mét".
    text = "Áp lực 3 kg/cm2, giá 40 triệu/m2."
    reader = verbalize_spoken_traced(text, "vi", lambda _text, spans, _sources: ["cardinal"] * len(spans))
    out = _rewrite(reader, text, "vi", [], _spans(slash_spans, text, "per", "per"))
    assert out == "Áp lực ba ki lô gam một xen ti mét vuông, giá bốn mươi triệu một mét vuông."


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
        ("vi", "Giá tính theo kg, điện 3.000 đồng/kWh.", "Giá tính theo ki lô gam, điện ba nghìn đồng một ki lô oát giờ."),
        ("vi", "Nhà 50 m², giá 40 triệu/m2.", "Nhà năm mươi mét vuông, giá bốn mươi triệu một mét vuông."),
        ("en", "Weights are in kg, sold by the kg.", "Weights are in kilograms, sold by the kilogram."),
        ("de", "1 kWh kostet 30 Cent/kWh.", "eine Kilowattstunde kostet dreißig Cent pro Kilowattstunde."),
        ("es", "Una finca de 1 ha y 500 ml de agua.", "Una finca de una hectárea y quinientos mililitros de agua."),
        ("en", "The car hit 186 mph on the straight.", "The car hit one hundred and eighty-six miles per hour on the straight."),
        ("en", "Steak is $12/lb this week.", "Steak is twelve dollars per pound this week."),
        ("en", "He is 6 ft 2 in tall.", "He is six feet two inches tall."),
        ("en", "Use a 10 foot pole.", "Use a ten foot pole."),
        ("en", "Preheat to 350 °F for 40 min.", "Preheat to three hundred and fifty degrees Fahrenheit for forty minutes."),
        ("en", "The flat is 900 sq ft, not 5 in a row.", "The flat is nine hundred square feet, not five in a row."),
    ],
)
def test_front_end_in_context(language, text, spoken):
    from src.piper.semantic_classifier import get_semantic_classifier

    assert verbalize_in_context([(text, language)], get_semantic_classifier(device="cpu")) == [spoken]

