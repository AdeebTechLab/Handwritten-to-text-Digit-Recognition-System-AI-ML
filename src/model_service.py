"""Loading the trained CNN and asking it for a prediction.

Kept separate from the Streamlit page so the same code can be exercised
from tests and scripts without starting the web app.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "model" / "inksight_cnn.keras"
METRICS_PATH = PROJECT_ROOT / "model" / "metrics.json"


@dataclass
class Prediction:
    digit: int
    confidence: float  # 0.0 to 1.0
    scores: list[float]  # one probability per digit, index = digit

    @property
    def top_scores(self) -> list[tuple[int, float]]:
        """The three most likely digits, best first."""
        ranked = sorted(enumerate(self.scores), key=lambda item: item[1], reverse=True)
        return ranked[:3]


class ModelNotFoundError(RuntimeError):
    """Raised when the trained model file is missing."""


def load_model(model_path: Path = MODEL_PATH):
    """Load the trained Keras model from disk."""
    if not Path(model_path).exists():
        raise ModelNotFoundError(
            "The trained model file is missing. Run `python train_model.py` "
            "once to train it, then start the app again."
        )
    # Imported here so preprocessing tests stay fast and do not need
    # TensorFlow just to import this module's helpers.
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


def predict_digit(model, processed_image: np.ndarray) -> Prediction:
    """Predict one digit from a preprocessed (28, 28) image."""
    batch = np.asarray(processed_image, dtype=np.float32).reshape(1, 28, 28, 1)
    probabilities = model.predict(batch, verbose=0)[0]
    scores = [float(value) for value in probabilities]
    digit = int(np.argmax(probabilities))
    return Prediction(digit=digit, confidence=scores[digit], scores=scores)


def load_metrics(metrics_path: Path = METRICS_PATH) -> dict | None:
    """Read the training metrics written by train_model.py, if present.

    The page shows the accuracy from this file only. If the file is not
    there, the page says nothing about accuracy rather than guessing.
    """
    path = Path(metrics_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
