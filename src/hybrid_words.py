"""Hybrid English words / name mode.

Handwritten capital letters are segmented one by one and read by a
CNN trained on the EMNIST Letters dataset (real handwriting, 26
classes, upper and lower case merged by the dataset, so the answer
is shown in capital letters). This is honest letter-by-letter
reading: it works when letters are separated and written clearly,
and it is not cursive/joined handwriting recognition. The page
guidance says exactly that.

If the recognised words are a number written in words ("TWENTY
FIVE"), the numeric value is shown too. A typed converter is also
provided for the same job, clearly labelled as typed input.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.hybrid_common import (
    HybridInputError,
    batch_frames,
    ink_from_input,
    segment_characters,
    word_gaps,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LETTERS_MODEL_PATH = PROJECT_ROOT / "model" / "letters_cnn.keras"
HYBRID_METRICS_PATH = PROJECT_ROOT / "model" / "hybrid_metrics.json"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class HybridModelError(RuntimeError):
    """Raised when a hybrid model file is missing or cannot load."""


def load_letters_model(model_path: Path = LETTERS_MODEL_PATH):
    if not Path(model_path).exists():
        raise HybridModelError(
            "The English letters model file is missing. Run "
            "`python train_hybrid_models.py` once to train it, then "
            "start the app again. The digit pages still work."
        )
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


def load_hybrid_metrics(metrics_path: Path = HYBRID_METRICS_PATH) -> dict | None:
    path = Path(metrics_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@dataclass
class LetterReading:
    letter: str
    confidence: float
    alternatives: list[tuple[str, float]]


@dataclass
class TextResult:
    text: str
    readings: list[LetterReading]
    warnings: list[str] = field(default_factory=list)
    numeric_value: str | None = None

    @property
    def mean_confidence(self) -> float:
        return float(np.mean([reading.confidence for reading in self.readings]))


def recognise_text(model, image, source: str) -> TextResult:
    """Read separated handwritten capital letters as text."""
    ink = ink_from_input(image, source)
    segmentation = segment_characters(ink, max_characters=40)
    characters = segmentation.characters
    gaps = word_gaps(characters)

    probabilities = model.predict(batch_frames(characters), verbose=0)
    readings: list[LetterReading] = []
    letters: list[str] = []
    for index, row in enumerate(probabilities):
        ranked = np.argsort(row)[::-1]
        letter = LETTERS[int(ranked[0])]
        if index > 0 and gaps[index - 1]:
            letters.append(" ")
        letters.append(letter)
        readings.append(
            LetterReading(
                letter=letter,
                confidence=float(row[ranked[0]]),
                alternatives=[
                    (LETTERS[int(choice)], float(row[choice]))
                    for choice in ranked[:3]
                ],
            )
        )

    text = "".join(letters).strip()
    warnings = list(segmentation.warnings)
    if any(reading.confidence < 0.50 for reading in readings):
        warnings.append(
            "One or more letters were not read with confidence. "
            "Write capital letters, separated, bigger and clearer, "
            "then try again."
        )

    numeric_value = None
    try:
        numeric_value = str(words_to_number(text))
    except ValueError:
        numeric_value = None

    return TextResult(
        text=text,
        readings=readings,
        warnings=warnings,
        numeric_value=numeric_value,
    )


# ---------------------------------------------------------------------------
# Number words -> value (typed converter and recognised-text bonus)
# ---------------------------------------------------------------------------

_SMALL_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90,
}
_SCALE_WORDS = {
    "thousand": 10**3,
    "million": 10**6,
    "billion": 10**9,
    "trillion": 10**12,
    "quadrillion": 10**15,
    "quintillion": 10**18,
}


def words_to_number(text: str) -> int:
    """Convert English number words to an integer.

    Accepts forms like "twenty five", "two thousand twenty-six",
    "one hundred and five", "nine quadrillion ...". Raises
    ValueError for anything that is not a number in words, so a
    recognised name never turns into a fake value.
    """
    tokens = (
        text.lower().replace("-", " ").replace(",", " ").split()
    )
    tokens = [token for token in tokens if token != "and"]
    if not tokens:
        raise ValueError("no number words given")

    total = 0
    current = 0
    last_scale = None
    seen_any = False
    for token in tokens:
        if token in _SMALL_WORDS:
            current += _SMALL_WORDS[token]
            seen_any = True
        elif token == "hundred":
            if current == 0:
                current = 1
            current *= 100
            seen_any = True
        elif token in _SCALE_WORDS:
            scale = _SCALE_WORDS[token]
            if last_scale is not None and scale >= last_scale:
                raise ValueError("number words are out of order")
            if current == 0:
                current = 1
            total += current * scale
            current = 0
            last_scale = scale
            seen_any = True
        else:
            raise ValueError(f"'{token}' is not a number word")
    if not seen_any:
        raise ValueError("no number words given")
    return total + current
