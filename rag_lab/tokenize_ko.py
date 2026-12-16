"""BM25 용 한국어 토크나이저.

조사·어미를 떼고 의미 있는 형태소(명사, 동사·형용사 어간, 영문, 숫자)만 남긴다.
"가치주의", "가치주는" -> "가치주". 영문은 소문자로 맞춘다 ("PBR" -> "pbr").
"""
from __future__ import annotations

from functools import lru_cache

KEEP_TAGS = ("NNG", "NNP", "NNB", "NR", "SL", "SN", "SH", "XR", "VV", "VA", "MM")


@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _kiwi().tokenize(text):
        if tok.tag.startswith(KEEP_TAGS):
            form = tok.form.lower()
            if tok.tag == "MM" and form != "저":  # "저PBR", "저변동성"의 '저'만 살린다
                continue
            tokens.append(form)
    return tokens
