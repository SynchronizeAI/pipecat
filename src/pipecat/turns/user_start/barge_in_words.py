#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Closed-class English and Korean discourse particles for turn detection."""

ACKNOWLEDGEMENT_TOKENS = frozenset(
    "uh-huh|mm-hmm|mhm|mm|yeah|yeah yeah|okay|okay okay|right|got it|i see|네네|아 네|예예|아 예|응|응응|아하|음|어".split("|")
)
INTERRUPTION_TOKENS = frozenset(
    "stop|wait|hold on|sorry|잠깐|잠깐만요|아니 잠깐|"
    "no|hang on|hold up|one second|just a second|"
    "excuse me|pause|잠깐만|잠깐요|잠시만|잠시만요|"
    "그만|그만요|아니요|아뇨|저기요".split("|")
)
FILLER_TOKENS = frozenset({"um", "uh", "음", "어"})


def _normalise(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _unmatched_words(text: str, tokens: set[str] | frozenset[str]) -> int:
    words = [word for part in text.split() if (word := _normalise(part))]
    lexicon = {_normalise(token) for token in tokens}
    costs = [0] + [len(words) + 1] * len(words)
    for start in range(len(words)):
        costs[start + 1] = min(costs[start + 1], costs[start] + 1)
        phrase = ""
        for stop in range(start, len(words)):
            phrase += words[stop]
            if phrase in lexicon:
                costs[stop + 1] = min(costs[stop + 1], costs[start])
    return costs[-1]


def _covered(text: str, tokens: set[str] | frozenset[str]) -> bool:
    return bool(_normalise(text)) and not _unmatched_words(text, tokens)


def _starts_with_token(text: str, tokens: set[str] | frozenset[str]) -> bool:
    lexicon = {_normalise(token) for token in tokens if _normalise(token)}
    words = [_normalise(part) for part in text.split()]
    return any("".join(words[:stop]) in lexicon for stop in range(1, len(words) + 1))


def _classify_text(text, bot_active, min_words, ack_tokens, interrupt_tokens, ignore_filler_only):
    ack = bot_active and _covered(text, ack_tokens)
    filler = (bot_active or ignore_filler_only) and _covered(text, FILLER_TOKENS)
    interruption = bot_active and _starts_with_token(text, interrupt_tokens)
    words = _unmatched_words(text, ack_tokens) if bot_active and ack_tokens else len(text.split())
    cls = (
        "backchannel" if ack else "filler" if filler else "interrupt" if interruption else "speech"
    )
    should_trigger = interruption or words >= (min_words if bot_active else 1)
    return {"words": words, "class": cls, "bot_active": bot_active}, ack, filler, should_trigger
