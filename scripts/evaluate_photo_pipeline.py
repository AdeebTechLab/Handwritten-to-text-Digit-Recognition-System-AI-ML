"""Prove the camera-photo path works without a real camera.

Each sampled MNIST test digit is rendered as dark ink on light paper,
at a random size and position, slightly rotated, with brightness
variation, a light shadow gradient, and sensor-like noise - a fair
imitation of a webcam photo of paper. The photo then goes through the
exact preprocessing the Camera and Upload tabs use.

Usage:  python scripts/evaluate_photo_pipeline.py --samples 200
Writes: reports/photo_pipeline.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_service import load_model  # noqa: E402
from src.preprocessing import NoDigitFoundError, preprocess_photo  # noqa: E402


def render_paper_photo(digit_image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    paper_level = int(rng.integers(228, 252))
    ink_level = int(rng.integers(15, 80))
    size = int(rng.integers(260, 460))

    # MNIST ink is bright on dark; paper ink is dark on light.
    digit = digit_image.astype(np.float32) / 255.0
    rendered = paper_level - digit * (paper_level - ink_level)
    digit_pil = Image.fromarray(rendered.astype(np.uint8)).resize(
        (size, size), Image.LANCZOS
    )

    photo = Image.new("L", (960, 720), paper_level)
    x = int(rng.integers(20, 960 - size - 20))
    y = int(rng.integers(20, 720 - size - 20))
    photo.paste(digit_pil, (x, y))
    photo = photo.rotate(
        float(rng.uniform(-7, 7)), resample=Image.BILINEAR, fillcolor=paper_level
    )

    array = np.asarray(photo, dtype=np.float32)
    # Uneven light: a soft shadow falling across the paper.
    shadow = np.linspace(0, float(rng.uniform(0, 45)), 960, dtype=np.float32)
    array = array - shadow[np.newaxis, :]
    # Sensor noise.
    array = array + rng.normal(0, 5, array.shape).astype(np.float32)
    array = np.clip(array, 0, 255).astype(np.uint8)

    photo = Image.fromarray(array).filter(ImageFilter.GaussianBlur(radius=1.1))
    return np.asarray(photo.convert("RGB"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    rng = np.random.default_rng(11)
    indices = rng.choice(len(x_test), size=args.samples, replace=False)

    processed = []
    kept_truth = []
    rejected = 0
    for index in indices:
        photo = render_paper_photo(x_test[index], rng)
        try:
            processed.append(preprocess_photo(photo))
            kept_truth.append(y_test[index])
        except NoDigitFoundError:
            rejected += 1

    model = load_model()
    batch = np.stack(processed).reshape(-1, 28, 28, 1)
    predicted = np.argmax(model.predict(batch, verbose=0), axis=1)
    truth = np.asarray(kept_truth)
    correct = int((predicted == truth).sum())
    accuracy = correct / args.samples  # rejected photos count as not correct

    result = {
        "samples": int(args.samples),
        "photo_pipeline_accuracy": float(accuracy),
        "correct": correct,
        "rejected_no_digit_found": int(rejected),
        "method": (
            "MNIST test digits rendered as dark ink on light paper at "
            "random size/position/rotation with shadow and noise, then "
            "camera photo preprocessing, then model"
        ),
        "note": (
            "Synthetic paper photos. A real webcam capture still needs "
            "testing on the user's PC (localhost + camera permission)."
        ),
    }
    report_path = PROJECT_ROOT / "reports" / "photo_pipeline.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"Photo pipeline: {correct}/{args.samples} correct "
        f"({accuracy * 100:.2f}%), {rejected} rejected"
    )
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
