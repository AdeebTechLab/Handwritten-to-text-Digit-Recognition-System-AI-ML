"""Auto-detect routing tests with stub models.

The real CNNs are measured elsewhere; here the routing decisions are
tested: one page, no mode selection, the system picks Digit /
Number / English words / Sign / Signature pattern from model
confidences and writing shape.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.auto_detect import COMMON_WORDS, recognise_auto
from src.hybrid_common import HybridInputError, ink_from_input, segment_characters
from src.hybrid_signature import save_enrollment
from src.hybrid_signs import SIGNS
from src.hybrid_words import LETTERS
from tests.test_hybrid import signature_ink


class StubModel:
    """Returns queued probability rows, one batch per predict call."""

    def __init__(self, rows):
        self.rows = [np.asarray(row, dtype=np.float64) for row in rows]

    def predict(self, frames, verbose=0):
        count = len(frames)
        rows, self.rows = self.rows[:count], self.rows[count:]
        return np.stack(rows)


def prob_row(size, index, confidence):
    row = np.full(size, (1.0 - confidence) / (size - 1))
    row[index] = confidence
    return row


def digit_stub(pairs):
    return StubModel([prob_row(10, digit, conf) for digit, conf in pairs])


def letter_stub(pairs):
    return StubModel(
        [prob_row(26, LETTERS.index(letter), conf) for letter, conf in pairs]
    )


def sign_stub(sign, confidence):
    return StubModel([prob_row(len(SIGNS), SIGNS.index(sign), confidence)])


def canvas(boxes, shape=(380, 680)):
    image = np.full((shape[0], shape[1], 4), 255, dtype=np.uint8)
    for top, bottom, left, right in boxes:
        image[top:bottom, left:right, :3] = 24
    return image


def character_boxes(count):
    return [
        (90, 290, 40 + index * 130, 130 + index * 130)
        for index in range(count)
    ]


class TestAutoDetectRouting(unittest.TestCase):
    def test_single_digit(self):
        result = recognise_auto(
            canvas(character_boxes(1)),
            "Drawn",
            digit_stub([(7, 0.99)]),
            letter_stub([("Z", 0.40)]),
            sign_stub("?", 0.50),
            signature_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(result.detected_type, "Digit")
        self.assertEqual(result.value, "7")

    def test_distinctive_sign_beats_digit_lookalike(self):
        # % reads as a confident 8 to the digit model; sign must win.
        result = recognise_auto(
            canvas(character_boxes(1)),
            "Drawn",
            digit_stub([(8, 0.99)]),
            letter_stub([("Q", 0.80)]),
            sign_stub("%", 0.99),
            signature_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(result.detected_type, "Sign")
        self.assertEqual(result.value, "%")
        self.assertIn("Percent", result.detail)

    def test_single_letter(self):
        result = recognise_auto(
            canvas(character_boxes(1)),
            "Drawn",
            digit_stub([(9, 0.90)]),
            letter_stub([("A", 0.93)]),
            sign_stub("(", 0.40),
            signature_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(result.detected_type, "English words")
        self.assertEqual(result.value, "A")

    def test_full_number(self):
        result = recognise_auto(
            canvas(character_boxes(4)),
            "Drawn",
            digit_stub([(2, 0.99), (0, 0.99), (2, 0.99), (6, 0.99)]),
            letter_stub([("Z", 0.7), ("O", 0.7), ("Z", 0.7), ("G", 0.7)]),
            sign_stub("%", 0.30),
            signature_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(result.detected_type, "Number")
        self.assertEqual(result.value, "2026")
        self.assertIn("two thousand twenty-six", result.detail)

    def test_english_word_beats_number_lookalike(self):
        # HELLO reads as 48110 to the digit model; the real-word
        # reading must win.
        result = recognise_auto(
            canvas(character_boxes(5)),
            "Drawn",
            digit_stub([(4, 0.92)] * 5),
            letter_stub(
                [("H", 0.99), ("E", 0.98), ("L", 0.50), ("L", 0.50), ("O", 0.47)]
            ),
            sign_stub("+", 0.30),
            signature_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(result.detected_type, "English words")
        self.assertEqual(result.value.replace(" ", ""), "HELLO")

    def test_equal_sign_two_bars(self):
        result = recognise_auto(
            canvas([(140, 165, 240, 440), (220, 245, 240, 440)]),
            "Drawn",
            digit_stub([(7, 0.98), (7, 0.98)]),
            letter_stub([("Z", 0.50), ("Z", 0.50)]),
            sign_stub("=", 0.99),
            signature_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(result.detected_type, "Sign")
        self.assertEqual(result.value, "=")

    def test_signature_enrolled_and_not_enrolled(self):
        directory = Path(tempfile.mkdtemp())
        save_enrollment(
            "Muhammad Akhtar",
            [signature_ink(seed) for seed in range(5)],
            directory=directory,
        )
        image = np.full((380, 680, 4), 255, dtype=np.uint8)
        ink = signature_ink(99)
        image[110:270, 80:600, :3] = (255 - ink).astype(np.uint8)[:, :, None]

        matched = recognise_auto(
            image,
            "Drawn",
            digit_stub([(7, 0.50)]),
            letter_stub([("Z", 0.40)]),
            sign_stub("+", 0.40),
            signature_dir=directory,
        )
        self.assertEqual(matched.detected_type, "Signature pattern")
        self.assertEqual(matched.value, "Muhammad Akhtar")

        not_enrolled = recognise_auto(
            image,
            "Drawn",
            digit_stub([(7, 0.50)]),
            letter_stub([("Z", 0.40)]),
            sign_stub("+", 0.40),
            signature_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(not_enrolled.detected_type, "Signature pattern")
        self.assertTrue(not_enrolled.needs_enrollment)

    def test_no_personal_names_hardcoded(self):
        # Names must be read from their letters, not an answer list.
        self.assertNotIn("AKHTAR", COMMON_WORDS)
        self.assertNotIn("MUHAMMAD", COMMON_WORDS)

    def test_wide_joined_component_counts_against_number(self):
        # Regression (user screenshot): AKHTAR written with joined
        # letters produced one component far wider than tall, yet
        # the number reading 41172 (80.3%) beat English words
        # (76%). A digit cannot have that wide shape, so the words
        # reading must win when the scores are otherwise close.
        boxes = [
            (90, 290, 40, 130),
            (90, 290, 160, 250),
            (90, 290, 280, 640),  # joined letters: 360 wide, 200 tall
            (90, 290, 680, 770),
            (90, 290, 800, 890),
        ]
        result = recognise_auto(
            canvas(boxes, shape=(380, 960)),
            "Drawn",
            digit_stub(
                [(4, 0.61), (1, 0.99), (1, 0.47), (7, 0.99), (2, 0.94)]
            ),
            letter_stub(
                [("A", 0.98), ("L", 0.57), ("I", 0.24), ("M", 0.99), ("R", 0.90)]
            ),
            sign_stub("%", 0.30),
            signature_dir=Path(tempfile.mkdtemp()),
        )
        self.assertEqual(result.detected_type, "English words")

    def test_joined_letters_split_at_crossbar_bridge(self):
        # Two letter-sized blocks joined by a one-brush-thick bridge
        # (like H-T touching through the crossbar) must separate.
        image = np.full((380, 760, 4), 255, dtype=np.uint8)
        image[90:260, 40:130, :3] = 24  # separate character
        image[90:260, 220:320, :3] = 24  # joined left letter
        image[90:260, 350:450, :3] = 24  # joined right letter
        image[165:180, 320:350, :3] = 24  # crossbar bridge
        segmentation = segment_characters(ink_from_input(image, "Drawn"))
        self.assertEqual(len(segmentation.characters), 3)

    def test_lowercase_k_fragments_merge(self):
        # A quickly drawn lowercase k separates into a tall stem and
        # a smaller diagonal part; they are one character.
        image = np.full((380, 760, 4), 255, dtype=np.uint8)
        image[90:290, 40:130, :3] = 24  # separate character
        image[90:290, 220:238, :3] = 24  # k stem
        image[130:260, 241:285, :3] = 24  # k diagonal part
        image[90:290, 420:510, :3] = 24  # separate character
        segmentation = segment_characters(ink_from_input(image, "Drawn"))
        self.assertEqual(len(segmentation.characters), 3)

    def test_empty_canvas_rejected(self):
        with self.assertRaises(HybridInputError):
            recognise_auto(
                canvas([]),
                "Drawn",
                digit_stub([(7, 0.99)]),
                letter_stub([("Z", 0.40)]),
                sign_stub("?", 0.50),
                signature_dir=Path(tempfile.mkdtemp()),
            )


if __name__ == "__main__":
    unittest.main()
