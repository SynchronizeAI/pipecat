#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Small transcript checks used by turn endpointing."""

import re
from itertools import takewhile

_NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine oh 영 공 일 이 삼 사 오 육 륙 칠 팔 구 "
    "하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉".split()
)
_TRAILING_PUNCTUATION = ".,!?:;…)]}»”’\"'"
# Sino-Korean digits read in chunks ("공일공 일이삼사") and counted amounts ("삼만 오천").
_KO_NUMERAL = re.compile(r"[\d공영일이삼사오육륙칠팔구십백천만억]+")
_KO_COUNTED = re.compile(r"[\d공영일이삼사오육륙칠팔구십백천][십백천만억]")


def _ends_with_korean_number(words: list[str]) -> bool:
    """Return whether the words end in two numeral words, a long one, or a counted one.

    Two-syllable words made only of digit syllables (이사, 오이, 사이) are ordinary words and
    count only after another numeral word.
    """
    tail = list(takewhile(_KO_NUMERAL.fullmatch, reversed(words)))
    last = tail[0] if tail else ""
    return len(tail) > 1 or len(last) > 2 or bool(_KO_COUNTED.search(last))


def ends_with_number(text: str) -> bool:
    """Return whether the transcript ends in a digit or number word, in English or Korean."""
    words = text.rstrip().rstrip(_TRAILING_PUNCTUATION).split()
    if not words:
        return False
    last = words[-1].casefold()
    return (
        last[-1:].isdigit()
        or last in _NUMBER_WORDS
        or _ends_with_korean_number([w.rstrip(_TRAILING_PUNCTUATION) for w in words])
    )
