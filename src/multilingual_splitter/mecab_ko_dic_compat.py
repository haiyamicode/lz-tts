"""Give `mecab_ko_dic` the names both of its readers expect, whichever package's `__init__.py` was installed.

Two distributions install the same `mecab_ko_dic/__init__.py`: `mecab-ko-dic` 1.0.0 (our dependency; `DICDIR` +
`MECAB_ARGS`, read by wordfreq's Korean tokenizer) and `python-mecab-ko-dic` 2.1.1 (pulled in by g2pk through
python-mecab-ko; `dictionary_path`, read by python-mecab-ko). Their dictionary dirs (`dicdir/`, `dictionary/`) don't
collide, but the `__init__.py` that `uv sync` happens to install last wins, so a fresh venv breaks one reader or the
other (spot workers 2026-12-05: "module 'mecab_ko_dic' has no attribute 'MECAB_ARGS'" on every Korean request).
"""

from functools import cache
from pathlib import Path


@cache
def ensure_mecab_ko_dic() -> None:
    try:
        import mecab_ko_dic
    except ImportError:
        return
    root = Path(mecab_ko_dic.__file__).parent
    if not hasattr(mecab_ko_dic, "MECAB_ARGS"):  # mecab-ko-dic 1.0.0's value
        dicdir = root / "dicdir"
        mecab_ko_dic.DICDIR = str(dicdir)
        mecab_ko_dic.MECAB_ARGS = '-r "{}" -d "{}"'.format(dicdir / "mecabrc", dicdir)
    if not hasattr(mecab_ko_dic, "dictionary_path"):  # python-mecab-ko-dic 2.1.1's value
        mecab_ko_dic.dictionary_path = root / "dictionary"
