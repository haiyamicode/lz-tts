import pytest

from src.text_norm.speakable import speakable_word_slashes


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("By Leo Tolstoy/Tolstoi", "By Leo Tolstoy, Tolstoi"),
        ("and/or", "and, or"),
        ("he / she", "he, she"),
        ("Tolstoy/Tolstoi/Tolstoj.", "Tolstoy, Tolstoi, Tolstoj."),
        ("12/25", "12/25"),
        ("1/2", "1/2"),
        ("km/h", "km/h"),
        ("120 mg/dL", "120 mg/dL"),
        ("see example.com/about", "see example.com/about"),
        ("https://a.b/c/d", "https://a.b/c/d"),
        ("/usr/bin/env", "/usr/bin/env"),
        ("src/api/server.py", "src/api/server.py"),
    ],
)
def test_word_slashes(text: str, spoken: str) -> None:
    assert speakable_word_slashes(text) == spoken

