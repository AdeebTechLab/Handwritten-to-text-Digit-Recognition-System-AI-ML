"""Prove the whole canvas path works, not only raw MNIST images.

Each sampled MNIST test digit is pasted as black ink onto a large white
640x430 board, at a random size and random position - the way a person
actually draws. The board then goes through the exact preprocessing the
app uses, and the model predicts from that.

Usage:  python scripts/evaluate_canvas_pipeline.py --samples 200
Writes: reports/canvas_pipeline.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_service import load_model  # noqa: E402
from src.preprocessing import preprocess_canvas  # noqa: E402


def render_on_canvas(digit_image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Paste one MNIST digit (white on black) as ink on a white board."""
    size = int(rng.integers(200, 350))
    # MNIST ink is bright on dark; the canvas is dark ink on white.
    ink = Image.fromarray((255 - digit_image).astype(np.uint8)).resize(
        (size, size), Image.LANCZOS
    )
    board = Image.new("L", (640, 430), 255)
    x = int(rng.integers(10, 640 - size - 10))
    y = int(rng.integers(10, max(11, 430 - size - 10)))
    board.paste(ink, (x, y))

    canvas = np.full((430, 640, 4), 255, dtype=np.uint8)
    grey = np.asarray(board)
    canvas[:, :, 0] = grey
    canvas[:, :, 1] = grey
    canvas[:, :, 2] = grey
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    rng = np.random.default_rng(7)
    indices = rng.choice(len(x_test), size=args.samples, replace=False)

    processed = np.stack(
        [
            preprocess_canvas(render_on_canvas(x_test[index], rng))
            for index in indices
        ]
    ).reshape(-1, 28, 28, 1)

    model = load_model()
    predicted = np.argmax(model.predict(processed, verbose=0), axis=1)
    truth = y_test[indices]
    accuracy = float((predicted == truth).mean())

    result = {
        "samples": int(args.samples),
        "canvas_pipeline_accuracy": accuracy,
        "correct": int((predicted == truth).sum()),
        "method": (
            "MNIST test digits rendered as ink on a 640x430 white board at "
            "random size/position, then app preprocessing, then model"
        ),
    }
    report_path = PROJECT_ROOT / "reports" / "canvas_pipeline.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"Canvas pipeline: {result['correct']}/{args.samples} correct "
        f"({accuracy * 100:.2f}%)"
    )
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
