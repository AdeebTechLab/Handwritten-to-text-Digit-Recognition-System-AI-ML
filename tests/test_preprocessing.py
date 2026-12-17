"""Tests for turning a canvas drawing into a model-ready image.

Run from the project root:  python -m unittest discover -s tests -v
"""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.preprocessing import EmptyCanvasError, preprocess_canvas


def blank_canvas(width=640, height=430):
    return np.full((height, width, 4), 255, dtype=np.uint8)


def draw_seven(canvas, origin=(220, 90), size=240, width=20):
    image = Image.fromarray(canvas[:, :, :3])
    draw = ImageDraw.Draw(image)
    x, y = origin
    draw.line([(x, y), (x + size, y)], fill=(24, 34, 56), width=width)
    draw.line(
        [(x + size, y), (x + size // 3, y + size + 40)],
        fill=(24, 34, 56),
        width=width,
    )
    result = np.full((*canvas.shape[:2], 4), 255, dtype=np.uint8)
    result[:, :, :3] = np.asarray(image)
    return result


class TestPreprocessing(unittest.TestCase):
    def test_empty_canvas_is_rejected(self):
        with self.assertRaises(EmptyCanvasError):
            preprocess_canvas(blank_canvas())

    def test_none_canvas_is_rejected(self):
        with self.assertRaises(EmptyCanvasError):
            preprocess_canvas(None)

    def test_tiny_stray_click_is_rejected(self):
        canvas = blank_canvas()
        canvas[100:104, 100:104, :3] = 0
        with self.assertRaises(EmptyCanvasError):
            preprocess_canvas(canvas)

    def test_output_shape_and_range(self):
        processed = preprocess_canvas(draw_seven(blank_canvas()))
        self.assertEqual(processed.shape, (28, 28))
        self.assertEqual(processed.dtype, np.float32)
        self.assertGreaterEqual(float(processed.min()), 0.0)
        self.assertLessEqual(float(processed.max()), 1.0)
        self.assertGreater(float(processed.max()), 0.5)

    def test_digit_position_does_not_change_the_frame_much(self):
        top_left = preprocess_canvas(draw_seven(blank_canvas(), origin=(40, 30)))
        bottom_right = preprocess_canvas(
            draw_seven(blank_canvas(), origin=(330, 120))
        )
        difference = float(np.abs(top_left - bottom_right).mean())
        self.assertLess(difference, 0.05)

    def test_digit_size_does_not_change_the_frame_much(self):
        small = preprocess_canvas(
            draw_seven(blank_canvas(), origin=(250, 140), size=110, width=12)
        )
        large = preprocess_canvas(
            draw_seven(blank_canvas(), origin=(170, 60), size=300, width=26)
        )
        difference = float(np.abs(small - large).mean())
        self.assertLess(difference, 0.08)

    def test_ink_is_centred(self):
        processed = preprocess_canvas(draw_seven(blank_canvas(), origin=(60, 40)))
        yy, xx = np.mgrid[0:28, 0:28]
        centre_y = float((processed * yy).sum() / processed.sum())
        centre_x = float((processed * xx).sum() / processed.sum())
        self.assertAlmostEqual(centre_y, 13.5, delta=1.0)
        self.assertAlmostEqual(centre_x, 13.5, delta=1.0)


if __name__ == "__main__":
    unittest.main()
