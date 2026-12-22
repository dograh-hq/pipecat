#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Utilities for normalizing word-timestamp streams from TTS services."""

import math
import re
from collections.abc import Sequence
from itertools import accumulate

from pipecat.utils.context.word_timestamp_tracker import WordTime, word_time_end
from pipecat.utils.string import SENTENCE_ENDING_PUNCTUATION

_PAUSE_MARKS = SENTENCE_ENDING_PUNCTUATION | {",", "，", "、", "،"}
_CLOSERS = "\"'”’»›)]}）】」』》〉"


def estimate_word_end_times(words: Sequence[str], duration: float) -> list[float]:
    """Estimate word ends in seconds from a known audio duration.

    Square-root weighting limits the influence of long words. Interior
    punctuation adds time for a pause before the next word.

    Args:
        words: Spoken words in order, including their punctuation.
        duration: Length of their audio in seconds.

    Returns:
        Cumulative end times, or an empty list for empty text or audio.
    """
    if not words or duration <= 0:
        return []
    weights = (
        math.sqrt(max(1, sum(char.isalnum() for char in word)))
        + (1.5 if i < len(words) - 1 and word.rstrip(_CLOSERS)[-1:] in _PAUSE_MARKS else 0)
        for i, word in enumerate(words)
    )
    cumulative = list(accumulate(weights))
    return [duration * (end / cumulative[-1]) for end in cumulative]


def merge_punct_tokens(word_times: Sequence[WordTime]) -> list[WordTime]:
    """Merge punctuation/space-only tokens into the preceding word.

    Some TTS services (e.g. Inworld) emit spaces and punctuation as separate
    word-timestamp tokens rather than attaching them to the adjacent word.
    This function collapses those tokens so downstream consumers always receive
    words with trailing punctuation already attached — identical to the format
    produced by ElevenLabs or Cartesia.

    A token is considered punct/space-only when its text contains no alphanumeric
    characters after stripping XML/HTML tags.  Such tokens are appended to the
    preceding word's text and their timestamp is discarded (the preceding word's
    timestamp is kept); when tokens carry an end, the merged word ends where the
    last token merged into it does.  Leading punct/space tokens with no preceding word are
    silently discarded.  Every output token is stripped of leading and trailing
    whitespace (spaces, tabs, newlines).

    Args:
        word_times: Raw list of ``(word, timestamp)`` pairs, or ``(word, timestamp,
            end)`` triples, from the TTS service.

    Returns:
        Merged list where every entry contains at least one alphanumeric character
        and has no leading or trailing whitespace.

    Example::

        merge_punct_tokens([("questions", 1.0), (", ", 1.2), ("explain", 1.4)])
        # → [("questions,", 1.0), ("explain", 1.4)]
    """
    merged: list[list] = []
    for word_time in word_times:
        word = word_time[0]
        stripped = re.sub(r"<[^>]+>", "", word)
        has_alnum = any(c.isalnum() for c in stripped)
        if not has_alnum:
            if merged:
                merged[-1][0] += word
                end = word_time_end(word_time)
                if end is not None:
                    merged[-1][2:] = [end]
            # else: leading punct/space with no preceding word → discard
        else:
            merged.append(list(word_time))
    return [(word.strip(), *rest) for word, *rest in merged]
