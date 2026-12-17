"""End-to-end checks: synthetic drawing -> preprocessing -> real model.

These need the trained model in model/inksight_cnn.keras. If it is not
there yet, the tests skip with a clear message instead of failing.
"""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.model_service import MODEL_PATH, load_model, predict_digit
from src.preprocessing import preprocess_canvas


def draw_digit_seven():
    image = Image.new("RGB", (640, 430), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(200, 80), (440, 80)], fill=(24, 34, 56), width=22)
    draw.line([(440, 80), (280, 360)], fill=(24, 34, 56), width=22)
    canvas = np.full((430, 640, 4), 255, dtype=np.uint8)
    canvas[:, :, :3] = np.asarray(image)
    return canvas


@unittest.skipUnless(MODEL_PATH.exists(), "trained model not present yet")
class TestModelPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_scores_are_probabilities_for_all_digits(self):
        processed = preprocess_canvas(draw_digit_seven())
        prediction = predict_digit(self.model, processed)
        self.assertEqual(len(prediction.scores), 10)
        self.assertAlmostEqual(sum(prediction.scores), 1.0, places=4)
        self.assertIn(prediction.digit, range(10))
        self.assertGreater(prediction.confidence, 0.0)
        self.assertLessEqual(prediction.confidence, 1.0)

    def test_hand_drawn_seven_is_recognised(self):
        processed = preprocess_canvas(draw_digit_seven())
        prediction = predict_digit(self.model, processed)
        self.assertEqual(prediction.digit, 7)


if __name__ == "__main__":
    unittest.main()
