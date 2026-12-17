"""Hybrid number mode: read a full handwritten number.

The writing is segmented into separate digits (see hybrid_common),
each digit goes through the same MNIST CNN as the assignment core,
and the digits are joined left to right. Leading zeros are kept,
because a code like 007 is not the same writing as 7. The number is
also written out in English words, using integer-string handling so
very large values (up to quadrillions and beyond) never lose digits
to floating-point rounding.

Honest limit: digits must be separated. Touching digits can merge
into one shape, and then no per-digit model can read them reliably;
the page says so instead of guessing silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.hybrid_common import (
    HybridInputError,
    batch_frames,
    ink_from_input,
    segment_characters,
)

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
]
_TENS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety",
]
_SCALES = [
    "", "thousand", "million", "billion", "trillion", "quadrillion",
    "quintillion", "sextillion", "septillion", "octillion",
    "nonillion", "decillion",
]


def _three_digits_to_words(value: int) -> str:
    parts = []
    hundreds, remainder = divmod(value, 100)
    if hundreds:
        parts.append(f"{_ONES[hundreds]} hundred")
    if remainder >= 20:
        tens, ones = divmod(remainder, 10)
        word = _TENS[tens]
        if ones:
            word = f"{word}-{_ONES[ones]}"
        parts.append(word)
    elif remainder:
        parts.append(_ONES[remainder])
    return " ".join(parts)


def number_to_words(digits: str) -> str:
    """English words for a digit string, e.g. "2026" -> words.

    Works on the string in groups of three, so a 16-digit value like
    9999999999999999 is exact. Leading zeros are read out ("zero
    zero seven") when they are part of the writing and the value
    itself is small enough for that to stay readable; for a long
    number the value words are given and the zeros are noted by the
    caller through the preserved digit string.
    """
    cleaned = digits.strip()
    if not cleaned or not cleaned.isdigit():
        raise ValueError("number_to_words needs a string of digits")
    value_part = cleaned.lstrip("0") or "0"
    leading_zeros = len(cleaned) - len(value_part)

    if value_part == "0":
        return "zero"

    groups = []
    remaining = value_part
    scale_index = 0
    while remaining:
        group = int(remaining[-3:])
        remaining = remaining[:-3]
        if group:
            if scale_index >= len(_SCALES):
                raise ValueError("number is too large to write in words")
            words = _three_digits_to_words(group)
            if _SCALES[scale_index]:
                words = f"{words} {_SCALES[scale_index]}"
            groups.append(words)
        scale_index += 1
    result = " ".join(reversed(groups))

    if leading_zeros and len(cleaned) <= 6:
        zeros = " ".join(["zero"] * leading_zeros)
        result = f"{zeros} {result}"
    return result


@dataclass
class DigitReading:
    digit: int
    confidence: float
    scores: list[float]


@dataclass
class NumberResult:
    digits: str
    words: str
    readings: list[DigitReading]
    warnings: list[str] = field(default_factory=list)

    @property
    def mean_confidence(self) -> float:
        return float(np.mean([reading.confidence for reading in self.readings]))

    @property
    def weakest_confidence(self) -> float:
        return min(reading.confidence for reading in self.readings)


def recognise_number(model, image, source: str) -> NumberResult:
    """Read a full number from a canvas drawing or photo.

    `model` is the core digit CNN. Raises HybridInputError with
    plain guidance when the writing cannot be segmented.
    """
    ink = ink_from_input(image, source)
    segmentation = segment_characters(ink, max_characters=24)
    characters = segmentation.characters

    probabilities = model.predict(batch_frames(characters), verbose=0)
    readings = []
    for row in probabilities:
        scores = [float(value) for value in row]
        digit = int(np.argmax(row))
        readings.append(
            DigitReading(digit=digit, confidence=scores[digit], scores=scores)
        )

    digits = "".join(str(reading.digit) for reading in readings)
    try:
        words = number_to_words(digits)
    except ValueError:
        words = ""

    warnings = list(segmentation.warnings)
    if any(reading.confidence < 0.60 for reading in readings):
        warnings.append(
            "One or more digits were not read with confidence. Write "
            "each digit bigger, separated, and in your normal style, "
            "then try again."
        )
    return NumberResult(
        digits=digits, words=words, readings=readings, warnings=warnings
    )
