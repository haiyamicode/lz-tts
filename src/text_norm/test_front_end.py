"""The VoxCPM text front end: case, slash and Roman numeral readings applied to the spoken text."""

import pytest

from src.piper.semantic_classifier import DEFAULT_CHECKPOINT, caps_spans, roman_spans, slash_spans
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


@pytest.mark.parametrize(
    "language, text, romans, spoken",
    [
        ("en", "Henry VIII's wives and World War II.", ("regnal", "cardinal"),
         "Henry the eighth's wives and World War two."),
        ("en", "I think part I is long.", ("keep", "cardinal"), "I think part one is long."),
        ("en", "Take vitamin C, copyright MMXXIV.", ("keep", "year"), "Take vitamin C, copyright twenty twenty-four."),
        ("de", "Unter Ludwig XIV. blühte die Kunst.", ("regnal",), "Unter Ludwig dem Vierzehnten blühte die Kunst."),
        ("de", "Das II. Vatikanische Konzil.", ("ordinal",), "Das zweite Vatikanische Konzil."),
        # Before a capital the period may end the sentence: it stays.
        ("de", "Es regierte Elisabeth II. Danach kam Karl.", ("regnal_f",), "Es regierte Elisabeth die Zweite. Danach kam Karl."),
        ("fr", "Le XIXe siècle et François Ier.", ("ordinal", "regnal"), "Le dix-neuvième siècle et François premier."),
        ("fr", "Louis XIV et Élisabeth II.", ("regnal", "regnal_f"), "Louis quatorze et Élisabeth deux."),
        ("vi", "Elizabeth II và thế kỷ XXI.", ("regnal_f", "cardinal"), "Elizabeth đệ nhị và thế kỷ hai mươi mốt."),
        ("vi", "Thế chiến II và lần thứ I.", ("ordinal", "cardinal"), "Thế chiến thứ hai và lần thứ nhất."),
        ("es", "La II República y Alfonso XIII.", ("ordinal", "regnal"), "La segunda República y Alfonso trece."),
        ("es", "El III Congreso y Felipe II.", ("ordinal", "regnal"), "El tercer Congreso y Felipe segundo."),
        ("it", "La II Guerra e Luigi XIV.", ("ordinal", "regnal"), "La seconda Guerra e Luigi quattordicesimo."),
        ("zh", "亨利VIII有六位妻子。", ("regnal",), "亨利八世有六位妻子。"),
        # A language with no Roman reading keeps the numeral.
        ("ja", "ヘンリーVIII", ("regnal",), "ヘンリーVIII"),
    ],
)
def test_rewrite_reads_roman_numerals(language, text, romans, spoken):
    found = roman_spans(text, language)
    assert len(found) == len(romans), [text[a:b] for a, b in found]
    spans = [(a, b, label) for (a, b), label in zip(found, romans)]
    assert _rewrite(Traced(text), text, language, [], [], spans) == spoken


def test_a_numeral_read_as_a_number_skips_its_case_reading():
    text = "WORLD WAR II ENDED"
    caps = [(a, b, "lower") for a, b in caps_spans(text)]
    romans = [(a, b, "cardinal") for a, b in roman_spans(text, "en")]
    assert _rewrite(Traced(text), text, "en", caps, [], romans) == "world war two ended"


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
        ("en", "Henry VIII had six wives, and I think he was cruel.",
         "Henry the eighth had six wives, and I think he was cruel."),
        ("en", "My uncle was wounded in World War I and never talked about it.",
         "My uncle was wounded in World War one and never talked about it."),
        ("en", "After World War II I moved to Paris.", "After World War two I moved to Paris."),
        ("en", "Take vitamin C every morning.", "Take vitamin C every morning."),
        ("en", "The nurse hung a new IV bag.", "The nurse hung a new IV bag."),
        ("en", "Queen Elizabeth II and King Charles III.", "Queen Elizabeth the second and King Charles the third."),
        ("fr", "Louis XIV a construit Versailles.", "Louis quatorze a construit Versailles."),
        ("de", "Unter Ludwig XIV. wuchs Frankreich.", "Unter Ludwig dem Vierzehnten wuchs Frankreich."),
        ("es", "El rey Felipe VI visitó Sevilla.", "El rey Felipe sexto visitó Sevilla."),
        ("it", "Il concilio Vaticano II durò tre anni.", "Il concilio Vaticano secondo durò tre anni."),
        ("vi", "Nữ hoàng Elizabeth II rất được kính trọng.", "Nữ hoàng Elizabeth đệ nhị rất được kính trọng."),
        ("zh", "伊丽莎白II世访问了中国。", "伊丽莎白二世访问了中国。"),
        ("zh", "AI技术发展很快。", "AI技术发展很快。"),
        # A title's period would end the sentence: the voice stops after "Mr." or draws it out.
        ("en", "Mr. Bennet made no answer.", "Mister Bennet made no answer."),
        ("en-GB", "Mr. and Mrs. Bennet lived at No. 4 Longbourn St., Herts.",
         "Mister and Missus Bennet lived at number four Longbourn Street, Herts."),
        ("en", "Capt. Smollett and Col. Fitzwilliam met Prof. Moriarty.",
         "Captain Smollett and Colonel Fitzwilliam met Professor Moriarty."),
        ("id", "Bab 1: Waktu Senja", "Bab satu: Waktu Senja"),
        ("id", "Pada abad ke-19, sekitar 600 orang tinggal di sana.",
         "Pada abad ke-sembilan belas, sekitar enam ratus orang tinggal di sana."),
        ("id", "Ia datang pukul 12 pada tahun 1920.", "Ia datang pukul dua belas pada tahun seribu sembilan ratus dua puluh."),
        # Not English: the English titles stay as written.
        ("fr", "M. Dupont et Mr. Smith.", "M. Dupont et Mr. Smith."),
    ],
)
def test_front_end_in_context(language, text, spoken):
    from src.piper.semantic_classifier import get_semantic_classifier

    assert verbalize_in_context([(text, language)], get_semantic_classifier(device="cpu")) == [spoken]



def test_caps_words_stop_at_chinese_japanese_korean_script():
    from src.piper.semantic_classifier import caps_spans

    assert caps_spans("伊丽莎白II世访问了中国。") == [(4, 6)]
    assert caps_spans("NHKのニュースを見た。") == [(0, 3)]
    assert caps_spans("每天吃维生素C对身体好。") == []
