"""Tests for hybrid modes that do not need trained models.

Number-words conversion, segmentation, and signature pattern
matching are pure image/text logic, so they are tested with
synthetic ink drawn as rectangles and strokes.

Run from the project root:  python -m unittest discover -s tests -v
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.hybrid_common import HybridInputError, segment_characters, word_gaps
from src.hybrid_number import number_to_words
from src.hybrid_signature import (
    delete_enrollment,
    extract_features,
    load_enrollment,
    save_enrollment,
    similarity,
    verify_signature,
)
from src.hybrid_words import words_to_number


def ink_with_boxes(boxes, shape=(200, 700)):
    ink = np.zeros(shape, dtype=np.float32)
    for top, bottom, left, right in boxes:
        ink[top:bottom, left:right] = 255.0
    return ink


def signature_ink(seed: int, style: str = "loop") -> np.ndarray:
    """A synthetic signature-like stroke pattern."""
    rng = np.random.default_rng(seed)
    ink = np.zeros((160, 520), dtype=np.float32)
    if style == "loop":
        t = np.linspace(0, 4.2 * np.pi, 900)
        x = 70 + t * 26 + rng.normal(0, 1.6, len(t))
        y = 82 + 42 * np.sin(t) * np.exp(-t / 14) + rng.normal(0, 1.6, len(t))
    else:
        x = np.linspace(60, 460, 900)
        y = 82 + 46 * np.sign(np.sin(x / 26.0)) + rng.normal(0, 1.6, len(x))
    for px, py in zip(x, y):
        ix, iy = int(px), int(py)
        ink[max(0, iy - 3) : iy + 4, max(0, ix - 3) : ix + 4] = 255.0
    return ink


class TestNumberWords(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(number_to_words("0"), "zero")
        self.assertEqual(number_to_words("7"), "seven")
        self.assertEqual(number_to_words("25"), "twenty-five")
        self.assertEqual(number_to_words("2026"), "two thousand twenty-six")
        self.assertEqual(number_to_words("1000000"), "one million")

    def test_large_and_leading_zeros(self):
        self.assertTrue(
            number_to_words("9999999999999999").startswith(
                "nine quadrillion nine hundred ninety-nine trillion"
            )
        )
        self.assertEqual(number_to_words("007"), "zero zero seven")

    def test_round_trip(self):
        for value in [0, 5, 25, 105, 2026, 12345, 1000000, 9999999999999999]:
            self.assertEqual(words_to_number(number_to_words(str(value))), value)
        self.assertEqual(words_to_number("twenty five"), 25)
        self.assertEqual(words_to_number("one hundred and five"), 105)

    def test_rejects_names(self):
        with self.assertRaises(ValueError):
            words_to_number("Muhammad Akhtar")


class TestSegmentation(unittest.TestCase):
    def test_separates_characters_and_word_gap(self):
        ink = ink_with_boxes(
            [
                (50, 150, 40, 90),
                (50, 150, 120, 170),
                (50, 150, 200, 250),
                (50, 150, 420, 470),
                (50, 150, 500, 550),
            ]
        )
        segmentation = segment_characters(ink)
        self.assertEqual(len(segmentation.characters), 5)
        self.assertEqual(
            word_gaps(segmentation.characters), [False, False, True, False]
        )

    def test_merges_dot_of_i(self):
        ink = ink_with_boxes([(80, 160, 100, 130), (40, 62, 102, 128)])
        segmentation = segment_characters(ink)
        self.assertEqual(len(segmentation.characters), 1)

    def test_empty_raises(self):
        with self.assertRaises(HybridInputError):
            segment_characters(np.zeros((100, 100), dtype=np.float32))


class TestSignaturePattern(unittest.TestCase):
    def test_genuine_beats_different(self):
        enrolled = extract_features(signature_ink(1))
        genuine = extract_features(signature_ink(2))
        different = extract_features(signature_ink(3, style="zigzag"))
        self.assertGreater(
            similarity(enrolled, genuine), similarity(enrolled, different) + 15
        )

    def test_enroll_verify_delete(self):
        directory = Path(tempfile.mkdtemp())
        samples = [signature_ink(seed) for seed in range(5)]
        saved = save_enrollment("Muhammad Akhtar", samples, directory=directory)
        self.assertEqual(saved.name, "Muhammad Akhtar")
        self.assertIsNotNone(load_enrollment(directory))

        genuine = verify_signature(signature_ink(99), directory=directory)
        self.assertTrue(genuine.matched)
        self.assertEqual(genuine.name, "Muhammad Akhtar")

        different = verify_signature(
            signature_ink(7, style="zigzag"), directory=directory
        )
        self.assertFalse(different.matched)
        self.assertLess(different.similarity, genuine.similarity)

        delete_enrollment(directory)
        self.assertIsNone(load_enrollment(directory))


if __name__ == "__main__":
    unittest.main()
