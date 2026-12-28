"""Where something heard falls in the text it should say (text_match)."""

from src.api.text_match import MAX_TRAILING_WORDS, text_positions

TEXT = "Chapter 1. It was 1990, and Marta walked home. The rain had stopped! Nobody was out."


def test_a_stretch_stops_after_the_last_word_it_said_with_its_punctuation():
    heard = "Chapter one. It was nineteen ninety, and Martha walked home."
    (end,) = text_positions(heard, TEXT, [len(heard)])
    assert TEXT[:end] == "Chapter 1. It was 1990, and Marta walked home. "


def test_each_piece_starts_at_the_first_word_it_says():
    heard = "Chapter one. It was 1990, and Marta walked home. The rain had stopped. Nobody"
    second = heard.index("The rain")
    third = heard.index("Nobody")
    starts = text_positions(heard, TEXT, [second, third, len(heard)])
    assert TEXT[starts[0] :].startswith("The rain")
    assert TEXT[starts[1] :].startswith("Nobody")
    assert TEXT[starts[2] :] == "was out."


def test_misheard_words_after_the_last_match_are_counted_on_but_not_without_end():
    heard = "Chapter 1 it was 1990 and " + " ".join(["zzz"] * 20)
    (end,) = text_positions(heard, TEXT, [len(heard)])
    said = TEXT[:end].split()
    assert len(said) == len("Chapter 1. It was 1990, and".split()) + MAX_TRAILING_WORDS


def test_a_language_without_spaces_is_matched_by_character():
    text = "今日は晴れです。明日は雨です。"
    heard = "今日は晴れです。"
    (end,) = text_positions(heard, text, [len(heard)], "ja")
    assert text[:end] == "今日は晴れです。"


def test_positions_never_go_back():
    heard = "nobody was out the rain had stopped"
    positions = text_positions(heard, TEXT, [heard.index("the"), len(heard)])
    assert positions[0] <= positions[1]
