#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Small transcript checks used by turn endpointing."""

_NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine oh 영 공 일 이 삼 사 오 육 칠 팔 구 "
    "하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉".split()
)
_TRAILING_PUNCTUATION = ".,!?:;…)]}»”’\"'"


def ends_with_number(text: str) -> bool:
    """Return whether the transcript ends in a digit or standalone number word."""
    token = text.rstrip().rstrip(_TRAILING_PUNCTUATION).rsplit(maxsplit=1)
    if not token:
        return False
    last = token[-1].casefold()
    return last[-1:].isdigit() or last in _NUMBER_WORDS
