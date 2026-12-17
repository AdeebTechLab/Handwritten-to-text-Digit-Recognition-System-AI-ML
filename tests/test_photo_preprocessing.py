"""Tests for the camera/uploaded-photo pipeline.

Synthetic paper photos: dark digit on light paper, with offset,
rotation, uneven light, and noise - the conditions a webcam photo
actually has. No real camera is needed to prove this code path.
"""

import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.preprocessing import NoDigitFoundError, preprocess_photo


def paper_photo(
    digit="7",
    size=(900, 700),
    paper=242,
    ink=35,
    offset=(300, 160),
    font_size=380,
    rotate=0,
    shadow=False,
    noise=0,
    seed=3,
):
    image = Image.new("L", size, paper)
    draw = ImageDraw.Draw(image)
    try:
        from PIL import ImageFont

        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size
        )
    except OSError:
        font = None
    draw.text(offset, digit, fill=ink, font=font)
    if rotate:
        image = image.rotate(rotate, resample=Image.BILINEAR, fillcolor=paper)
    array = np.asarray(image, dtype=np.float32)
    if shadow:
        gradient = np.linspace(0, 55, size[0], dtype=np.float32)
        array = array - gradient[np.newaxis, :]
    if noise:
        rng = np.random.default_rng(seed)
        array = array + rng.normal(0, noise, array.shape).astype(np.float32)
    array = np.clip(array, 0, 255).astype(np.uint8)
    photo = Image.fromarray(array).filter(ImageFilter.GaussianBlur(radius=1.2))
    return np.asarray(photo.convert("RGB"))


class TestPhotoPreprocessing(unittest.TestCase):
    def test_plain_paper_photo(self):
        processed = preprocess_photo(paper_photo())
        self.assertEqual(processed.shape, (28, 28))
        self.assertGreater(float(processed.max()), 0.5)
        self.assertLessEqual(float(processed.max()), 1.0)

    def test_offset_rotated_shadowed_noisy_photo(self):
        processed = preprocess_photo(
            paper_photo(offset=(120, 90), rotate=6, shadow=True, noise=7)
        )
        self.assertEqual(processed.shape, (28, 28))
        self.assertGreater(float(processed.sum()), 20)

    def test_blank_photo_is_rejected(self):
        blank = np.full((700, 900, 3), 243, dtype=np.uint8)
        with self.assertRaises(NoDigitFoundError):
            preprocess_photo(blank)

    def test_too_dark_photo_is_rejected(self):
        dark = np.full((700, 900, 3), 18, dtype=np.uint8)
        with self.assertRaises(NoDigitFoundError):
            preprocess_photo(dark)

    def test_small_specks_alone_are_rejected(self):
        photo = paper_photo(digit=" ", noise=4).copy()
        rng = np.random.default_rng(1)
        for _ in range(25):
            y, x = rng.integers(0, 700), rng.integers(0, 900)
            photo[y : y + 3, x : x + 3] = 60
        with self.assertRaises(NoDigitFoundError):
            preprocess_photo(photo)

    def test_ink_is_centred_like_mnist(self):
        processed = preprocess_photo(paper_photo(offset=(90, 60)))
        yy, xx = np.mgrid[0:28, 0:28]
        centre_y = float((processed * yy).sum() / processed.sum())
        centre_x = float((processed * xx).sum() / processed.sum())
        self.assertAlmostEqual(centre_y, 13.5, delta=1.2)
        self.assertAlmostEqual(centre_x, 13.5, delta=1.2)


if __name__ == "__main__":
    unittest.main()
