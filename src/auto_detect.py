"""Auto-detect: one writing page, no mode selection by the user.

The user writes anything - a single digit, a full number, English
words or a name, one sign, or their signature pattern - and presses
one Recognise button. This module decides what kind of writing it is
and routes it to the right existing model:

1. Signature first: if a pattern is enrolled on this computer and
   the writing matches it (similarity at/above the match level and
   the writing is wide like a signature), it is a signature.
2. One character: the digit, letter, and sign models all look at it.
   Distinctive signs (%, @, #, $, =, +, *, ?, :, ;) win when the
   sign model is very sure, because the digit model also answers
   confidently on them (a % looks like an 8 to it). Flat wide
   writing is a minus/equal sign. Otherwise the most confident of
   digit vs letter wins, with the sign score slightly discounted
   (the sign model is trigger-happy on digits like 1).
3. Several characters: joined letters are split at narrow ink
   bridges first, then every character is read as both a digit and
   a letter. Each reading is scored with a weakest-character-aware
   blend of its confidences; a word space and a plausible vowel
   share are small bonuses for words, and a component far wider
   than tall (joined letters) counts against the number reading,
   because no digit has that shape.
4. A wide joined pattern that no character model reads confidently
   is treated as a signature pattern that still needs enrollment.

When the top two readings are close, the result carries an
"also possible" line instead of pretending certainty. Ambiguous
shapes are real: a lone B can look like a 6, a lone S like a 5.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.hybrid_common import (
    HybridInputError,
    batch_frames,
    ink_from_input,
    segment_characters,
    to_model_frame,
    word_gaps,
)
from src.hybrid_number import DigitReading, NumberResult, number_to_words
from src.hybrid_signature import (
    SIGNATURE_DIR,
    VerifyResult,
    crop_ink,
    load_enrollment,
    verify_signature,
)
from src.hybrid_signs import SIGN_NAMES, SIGNS, SignResult
from src.hybrid_words import LETTERS, LetterReading, TextResult, words_to_number

# Signs whose shape no digit or letter really shares. When the sign
# model is this sure about one of them, it wins outright.
DISTINCTIVE_SIGNS = set("+%#@$=*?:;,")
DISTINCTIVE_SIGN_LEVEL = 0.88
# Generic sign readings are discounted: the sign model answers
# confidently on plain digits (1 -> /) and letters (T -> +).
SIGN_DISCOUNT = 0.92
# Top-two scores closer than this are reported as ambiguous.
AMBIGUITY_MARGIN = 0.08

# General English words only - no personal names. A name must be
# recognised from its letters, never from a hardcoded answer list.
COMMON_WORDS = {
    "HELLO", "WORLD", "COMPUTER", "SCIENCE", "STUDENT", "UNIVERSITY",
    "PAKISTAN",
    "NAME", "SIGN", "NUMBER", "DIGIT", "DIGITS", "ENGLISH", "WORDS",
    "WORD", "LETTER", "LETTERS", "SCHOOL", "COLLEGE", "CLASS",
    "TEACHER", "PROJECT", "SYSTEM", "RECOGNITION", "HANDWRITTEN",
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT",
    "NINE", "TEN", "TWENTY", "THIRTY", "FORTY", "FIFTY", "HUNDRED",
    "THOUSAND", "MILLION", "GOOD", "MORNING", "WELCOME", "THANK",
    "PLEASE", "YES", "NO", "THE", "AND", "FOR", "WITH", "THIS",
    "THAT", "FROM", "YOUR", "YOU", "ARE", "WAS", "HAS", "HAVE",
    "DAY", "YEAR", "TIME", "WORK", "HOME", "CITY", "BOOK", "PAGE",
    "WRITE", "READ", "DRAW", "CAMERA", "UPLOAD", "RESULT", "MODEL",
    "DATA", "TEST", "FINAL", "EXAM", "MARKS", "TOTAL", "DATE",
}


@dataclass
class AutoResult:
    detected_type: str  # Digit / Number / English words / Sign / Signature pattern
    value: str  # what was recognised, for display and history
    confidence: float  # 0..1 (signature: similarity / 100)
    detail: str = ""  # e.g. number in words, sign name, match line
    chips: list[tuple[str, float]] = field(default_factory=list)
    also_possible: str | None = None
    warnings: list[str] = field(default_factory=list)
    # Sub-results for richer panels / assignment score list.
    digit_scores: list[float] | None = None
    number: NumberResult | None = None
    text: TextResult | None = None
    sign: SignResult | None = None
    signature: VerifyResult | None = None
    needs_enrollment: bool = False


def _top(probabilities: np.ndarray) -> tuple[int, float]:
    index = int(np.argmax(probabilities))
    return index, float(probabilities[index])


def _digit_readings(probabilities: np.ndarray) -> list[DigitReading]:
    readings = []
    for row in probabilities:
        digit, confidence = _top(row)
        readings.append(
            DigitReading(
                digit=digit,
                confidence=confidence,
                scores=[float(value) for value in row],
            )
        )
    return readings


def _letter_readings(probabilities: np.ndarray) -> list[LetterReading]:
    readings = []
    for row in probabilities:
        ranked = np.argsort(row)[::-1]
        readings.append(
            LetterReading(
                letter=LETTERS[int(ranked[0])],
                confidence=float(row[ranked[0]]),
                alternatives=[
                    (LETTERS[int(choice)], float(row[choice]))
                    for choice in ranked[:3]
                ],
            )
        )
    return readings


def _sign_result(probabilities: np.ndarray) -> SignResult:
    ranked = np.argsort(probabilities)[::-1]
    sign = SIGNS[int(ranked[0])]
    return SignResult(
        sign=sign,
        name=SIGN_NAMES[sign],
        confidence=float(probabilities[ranked[0]]),
        alternatives=[
            (
                SIGNS[int(choice)],
                SIGN_NAMES[SIGNS[int(choice)]],
                float(probabilities[choice]),
            )
            for choice in ranked[:3]
        ],
    )


def recognise_auto(
    image,
    source: str,
    digit_model,
    letters_model=None,
    signs_model=None,
    signature_dir: Path = SIGNATURE_DIR,
) -> AutoResult:
    """Auto-detect the writing type and recognise it.

    `source` is "Drawn", "Camera", or "Upload". Letters/signs models
    may be None (failed to load); routing then uses what is available
    and never crashes the page.
    """
    ink = ink_from_input(image, source)
    cropped = crop_ink(ink)
    height, width = cropped.shape
    aspect = width / max(1, height)

    # 1. Enrolled signature pattern wins for wide matching writing.
    signature = None
    if load_enrollment(signature_dir) is not None:
        try:
            signature = verify_signature(cropped, directory=signature_dir)
        except HybridInputError:
            signature = None
    if signature is not None and signature.matched and (
        aspect >= 1.5 or signature.similarity >= 88.0
    ):
        return AutoResult(
            detected_type="Signature pattern",
            value=signature.name,
            confidence=signature.similarity / 100.0,
            detail=(
                f"Signature matched: {signature.name} "
                f"({signature.similarity:.1f}% similarity)."
            ),
            signature=signature,
        )

    segmentation = segment_characters(ink, max_characters=40)
    characters = segmentation.characters
    frames = batch_frames(characters)

    digit_probabilities = digit_model.predict(frames, verbose=0)
    digit_readings = _digit_readings(digit_probabilities)
    digit_mean = float(np.mean([r.confidence for r in digit_readings]))

    letter_readings: list[LetterReading] = []
    letter_mean = 0.0
    if letters_model is not None:
        letter_probabilities = letters_model.predict(frames, verbose=0)
        letter_readings = _letter_readings(letter_probabilities)
        letter_mean = float(np.mean([r.confidence for r in letter_readings]))

    sign = None
    if signs_model is not None:
        whole_frame = to_model_frame(ink.astype(np.float32))
        sign_probabilities = signs_model.predict(
            whole_frame.reshape(1, 28, 28, 1), verbose=0
        )[0]
        sign = _sign_result(sign_probabilities)

    warnings = list(segmentation.warnings)

    # 4 (checked early): wide joined pattern nobody reads confidently
    # is most likely a signature that is not enrolled yet. Flat signs
    # (-, =) and distinctive signs are excluded by their sign score.
    best_character = max(digit_mean, letter_mean)
    sign_confidence = sign.confidence if sign else 0.0
    if (
        len(characters) <= 2
        and aspect >= 2.6
        and best_character < 0.90
        and not (sign and sign.sign in {"-", "="} and sign_confidence >= 0.60)
    ):
        public_hosting = os.environ.get(
            "INKSIGHT_PUBLIC_HOSTING", ""
        ).strip().lower() in {"1", "true", "yes"}
        detail = (
            "This looks like a signature pattern. Signature "
            "enrollment is turned off on this public website; run "
            "InkSight AI on your own computer to enroll and check "
            "your pattern."
            if signature is None and public_hosting
            else "This looks like a signature pattern. Enroll your pattern "
            "first (write it 5 times in the Enroll signature box "
            "below), then the system will match it to your name."
            if signature is None
            else "This looks like a signature pattern, but it did not "
            "match the enrolled pattern. Write it in your normal "
            "style, same size and speed as when you enrolled it."
        )
        return AutoResult(
            detected_type="Signature pattern",
            value="Signature pattern",
            confidence=(
                signature.similarity / 100.0 if signature else 0.0
            ),
            detail=detail,
            signature=signature,
            needs_enrollment=signature is None,
            warnings=warnings,
        )

    if len(characters) == 1:
        return _single_character(
            digit_readings[0],
            letter_readings[0] if letter_readings else None,
            sign,
            aspect,
            warnings,
        )
    # Two-part signs (=, :, ;) can segment as 2-3 pieces. A very sure
    # distinctive/flat sign reading on the whole ink wins over a
    # forced number/words reading of the pieces.
    if (
        sign is not None
        and len(characters) <= 3
        and (
            (sign.sign in DISTINCTIVE_SIGNS and sign_confidence >= 0.88)
            or (sign.sign in {"-", "="} and sign_confidence >= 0.60 and aspect >= 1.8)
        )
        and digit_mean < 0.99
    ):
        return AutoResult(
            detected_type="Sign",
            value=sign.sign,
            confidence=sign.confidence,
            detail=f"{sign.sign} · {sign.name}",
            warnings=warnings,
            sign=sign,
        )
    return _multiple_characters(
        characters,
        digit_readings,
        digit_mean,
        letter_readings,
        letter_mean,
        warnings,
    )


def _single_character(digit, letter, sign, aspect, warnings) -> AutoResult:
    candidates: list[tuple[float, str]] = [(digit.confidence, "Digit")]
    if letter is not None:
        # The digit model answers very confidently on many letters
        # (B->6, H->4, C->0). A sure letter reading that is not a
        # digit lookalike (O, I, L, Z, S) gets a small bonus.
        bonus = (
            0.07
            if letter.confidence >= 0.85 and letter.letter not in "OILZS"
            else 0.0
        )
        candidates.append((letter.confidence + bonus, "English words"))
    if sign is not None:
        candidates.append((sign.confidence * SIGN_DISCOUNT, "Sign"))

    # Distinctive signs and flat signs win outright (see module note).
    sign_wins = False
    if sign is not None:
        if (
            sign.sign in DISTINCTIVE_SIGNS
            and sign.confidence >= DISTINCTIVE_SIGN_LEVEL
        ):
            sign_wins = True
        elif aspect >= 2.0 and sign.sign in {"-", "="} and sign.confidence >= 0.45:
            sign_wins = True

    if sign_wins:
        winner = "Sign"
    else:
        winner = max(candidates)[1]

    ranked = sorted(candidates, reverse=True)
    also_possible = None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < AMBIGUITY_MARGIN:
        other = ranked[1][1] if ranked[0][1] == winner else ranked[0][1]
        also_possible = _describe(other, digit, letter, sign)
    if sign_wins and digit.confidence >= 0.98:
        # e.g. % also reads as a very confident 8 to the digit model.
        also_possible = _describe("Digit", digit, letter, sign)

    if winner == "Sign" and sign is not None:
        return AutoResult(
            detected_type="Sign",
            value=sign.sign,
            confidence=sign.confidence,
            detail=f"{sign.sign} · {sign.name}",
            also_possible=also_possible,
            warnings=warnings,
            sign=sign,
        )
    if winner == "English words" and letter is not None:
        return AutoResult(
            detected_type="English words",
            value=letter.letter,
            confidence=letter.confidence,
            detail=f"Letter {letter.letter}",
            chips=[(letter.letter, letter.confidence)],
            also_possible=also_possible,
            warnings=warnings,
            text=TextResult(text=letter.letter, readings=[letter]),
        )
    return AutoResult(
        detected_type="Digit",
        value=str(digit.digit),
        confidence=digit.confidence,
        detail=f"You wrote the digit {digit.digit}",
        chips=[(str(digit.digit), digit.confidence)],
        also_possible=also_possible,
        warnings=warnings,
        digit_scores=digit.scores,
    )


def _describe(kind, digit, letter, sign) -> str:
    if kind == "Digit":
        return f"Digit {digit.digit} ({digit.confidence * 100:.0f}%)"
    if kind == "English words" and letter is not None:
        return f"English letter {letter.letter} ({letter.confidence * 100:.0f}%)"
    if kind == "Sign" and sign is not None:
        return f"Sign {sign.sign} {sign.name} ({sign.confidence * 100:.0f}%)"
    return kind


def _edit_distance(first: str, second: str) -> int:
    if abs(len(first) - len(second)) > 1:
        return 2
    previous = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        current = [i]
        for j, b in enumerate(second, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b))
            )
        previous = current
    return previous[-1]


def _hypothesis_score(confidences: list[float]) -> float:
    """Score one reading of the whole writing.

    Plain average lets two very sure characters hide one character
    the model barely believes (a joined H-T read as digit "1" at
    47% next to a 99% chip). Blending in the geometric mean makes
    the weakest character pull the score down, for both readings.
    """
    if not confidences:
        return 0.0
    values = np.clip(np.asarray(confidences, dtype=np.float64), 0.01, 1.0)
    mean = float(values.mean())
    geometric = float(np.exp(np.log(values).mean()))
    return 0.75 * mean + 0.25 * geometric


def _multiple_characters(
    characters, digit_readings, digit_mean, letter_readings, letter_mean, warnings
) -> AutoResult:
    gaps = word_gaps(characters)
    text = ""
    for index, reading in enumerate(letter_readings):
        if index > 0 and gaps[index - 1]:
            text += " "
        text += reading.letter
    text = text.strip()

    words_score = _hypothesis_score(
        [reading.confidence for reading in letter_readings]
    )
    if any(gaps):
        words_score += 0.03
    joined_letters = text.replace(" ", "")
    if len(joined_letters) >= 3:
        vowel_ratio = (
            sum(ch in "AEIOU" for ch in joined_letters) / len(joined_letters)
        )
        # Real words mix vowels and consonants; a letter reading
        # with a plausible vowel share is word-shaped evidence.
        if 0.15 <= vowel_ratio <= 0.65:
            words_score += 0.03
    # A reading that forms real English words is much more likely to
    # be words than a number whose digits happen to look like letters
    # (HELLO reads as 48110 to the digit model).
    words = text.split()
    joined = text.replace(" ", "")
    if words and all(word in COMMON_WORDS for word in words):
        words_score += 0.22
    elif joined in COMMON_WORDS:
        words_score += 0.22
    elif any(word in COMMON_WORDS for word in words):
        words_score += 0.06
    elif len(joined) >= 4 and letter_mean > 0.65 and any(
        _edit_distance(joined, word) <= 1 for word in COMMON_WORDS
    ):
        # One weak letter (L read as I, O read as A) should not turn
        # a clear English word into a number.
        words_score += 0.22
    number_score = _hypothesis_score(
        [reading.confidence for reading in digit_readings]
    )
    # Shape evidence: no digit is wider than it is tall. A component
    # far wider than tall is joined letters (or a wide letter), so
    # it counts strongly against the number reading and only
    # lightly against words, where joined letters explain it.
    wide_components = sum(
        1 for box in characters if box.width > 1.15 * box.height
    )
    if wide_components:
        number_score -= min(0.12, 0.08 * wide_components)
        words_score -= min(0.04, 0.02 * wide_components)

    also_possible = None
    digits = "".join(str(reading.digit) for reading in digit_readings)
    if abs(number_score - words_score) < 0.08 and letter_readings:
        if number_score >= words_score:
            also_possible = f"English words “{text}” ({letter_mean * 100:.0f}%)"
        else:
            also_possible = f"Number {digits} ({digit_mean * 100:.0f}%)"

    if letter_readings and words_score > number_score:
        numeric_value = None
        try:
            numeric_value = str(words_to_number(text))
        except ValueError:
            numeric_value = None
        detail = f"You wrote: {text}"
        if numeric_value is not None:
            detail += f" · Numeric value: {numeric_value}"
        if any(reading.confidence < 0.50 for reading in letter_readings):
            warnings = warnings + [
                "One or more letters were not read with confidence. "
                "Write capital letters, separated, bigger and clearer."
            ]
        return AutoResult(
            detected_type="English words",
            value=text,
            confidence=letter_mean,
            detail=detail,
            chips=[(r.letter, r.confidence) for r in letter_readings],
            also_possible=also_possible,
            warnings=warnings,
            text=TextResult(
                text=text,
                readings=letter_readings,
                warnings=warnings,
                numeric_value=numeric_value,
            ),
        )

    try:
        words = number_to_words(digits)
    except ValueError:
        words = ""
    if any(reading.confidence < 0.60 for reading in digit_readings):
        warnings = warnings + [
            "One or more digits were not read with confidence. Write "
            "each digit bigger and separated, then try again."
        ]
    number = NumberResult(
        digits=digits, words=words, readings=digit_readings, warnings=warnings
    )
    return AutoResult(
        detected_type="Number",
        value=digits,
        confidence=digit_mean,
        detail=(
            f"In English words: {words}" if words else "Full number"
        ),
        chips=[(str(r.digit), r.confidence) for r in digit_readings],
        also_possible=also_possible,
        warnings=warnings,
        number=number,
    )
