"""Hybrid signs mode: recognise one handwritten sign at a time.

There is no public MNIST-style dataset of handwritten signs, so the
sign CNN is trained on rendered sign shapes with heavy handwriting
style variation (rotation, shear, stroke thickness, noise) - see
train_hybrid_models.py, which documents exactly how the training
images are made and measures accuracy on held-out fonts and on
hand-drawn style stroke samples. The whole ink is framed as one
sign, so two-part signs like % : ; ? ! = work naturally.

Supported set (one sign at a time, drawn big): + - = % @ # $ ? ! * / . , : ; ( )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.hybrid_common import HybridInputError, ink_from_input, to_model_frame
from src.hybrid_words import HybridModelError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIGNS_MODEL_PATH = PROJECT_ROOT / "model" / "signs_cnn.keras"

# Order matters: it is the class order the model was trained with.
SIGNS = ["+", "-", "=", "%", "@", "#", "$", "?", "!", "*", "/", ".", ",", ":", ";", "(", ")"]
SIGN_NAMES = {
    "+": "Plus",
    "-": "Minus",
    "=": "Equal",
    "%": "Percent",
    "@": "At sign",
    "#": "Hash",
    "$": "Dollar",
    "?": "Question mark",
    "!": "Exclamation mark",
    "*": "Star / asterisk",
    "/": "Slash",
    ".": "Full stop / dot",
    ",": "Comma",
    ":": "Colon",
    ";": "Semicolon",
    "(": "Open bracket",
    ")": "Close bracket",
}


def load_signs_model(model_path: Path = SIGNS_MODEL_PATH):
    if not Path(model_path).exists():
        raise HybridModelError(
            "The signs model file is missing. Run "
            "`python train_hybrid_models.py` once to train it, then "
            "start the app again. The digit pages still work."
        )
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


@dataclass
class SignResult:
    sign: str
    name: str
    confidence: float
    alternatives: list[tuple[str, str, float]]  # sign, name, score
    warnings: list[str] = field(default_factory=list)


def recognise_sign(model, image, source: str) -> SignResult:
    """Read one sign from a canvas drawing or photo."""
    ink = ink_from_input(image, source)
    if int((ink > 0).sum()) < 60:
        raise HybridInputError(
            "The page looks empty. Draw one sign big in the middle, "
            "then press the recognise button."
        )
    frame = to_model_frame(ink.astype(np.float32))
    probabilities = model.predict(frame.reshape(1, 28, 28, 1), verbose=0)[0]
    ranked = np.argsort(probabilities)[::-1]
    sign = SIGNS[int(ranked[0])]
    confidence = float(probabilities[ranked[0]])

    warnings = []
    if confidence < 0.60:
        warnings.append(
            "The model is not very sure about this sign. Draw it "
            "bigger and clearer, one sign only, then try again."
        )
    return SignResult(
        sign=sign,
        name=SIGN_NAMES[sign],
        confidence=confidence,
        alternatives=[
            (
                SIGNS[int(choice)],
                SIGN_NAMES[SIGNS[int(choice)]],
                float(probabilities[choice]),
            )
            for choice in ranked[:3]
        ],
        warnings=warnings,
    )
