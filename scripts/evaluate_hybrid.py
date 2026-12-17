"""Measure hybrid mode accuracy honestly and record the results.

Run after training:
    python train_model.py            (digit model)
    python train_hybrid_models.py    (letters + signs models)
    python scripts/evaluate_hybrid.py

What is measured:
  Number    MNIST test digits composed into separated multi-digit
            numbers on a page. Per-digit accuracy and full-number
            exact-match rate are reported separately, by length,
            because exact match naturally falls as numbers grow.
  Words     Names/words composed from held-out EMNIST test letters
            (MUHAMMAD AKHTAR, HELLO, COMPUTER), read letter by
            letter. Per-letter and exact-text rates.
  Signs     Hand-drawn style stroke samples (pen paths with jitter
            and thickness variation), one sign at a time. The
            held-out-font test accuracy is in hybrid_metrics.json.
  Signature Synthetic pattern variations: genuine variations of an
            enrolled pattern versus clearly different patterns.
            Similarity scores only - no accuracy claim.

Writes reports/hybrid_evaluation.json and adds the number and
signature sections to model/hybrid_metrics.json for the Model
information page. Nothing here is hardcoded into the app; the app
only displays these measured numbers.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_number import recognise_number  # noqa: E402
from src.hybrid_signature import (  # noqa: E402
    MATCH_THRESHOLD,
    save_enrollment,
    verify_signature,
)
from src.hybrid_signs import SIGNS, load_signs_model, recognise_sign  # noqa: E402
from src.hybrid_words import load_letters_model, recognise_text  # noqa: E402
from src.model_service import load_model  # noqa: E402
from train_hybrid_models import load_emnist_letters, update_metrics  # noqa: E402

SEED = 2026


def compose_page(
    glyphs: list[np.ndarray],
    rng: np.random.Generator,
    glyph_height: int = 150,
    gap_range: tuple[int, int] = (26, 54),
    word_breaks: set[int] | None = None,
) -> np.ndarray:
    """Place 28x28 glyphs on a white page like separated writing.

    `word_breaks` holds indices after which a wider word gap is used.
    Returns an RGB array (dark ink on white), like a canvas drawing.
    """
    word_breaks = word_breaks or set()
    placements = []
    x = 40
    page_height = glyph_height + 90
    for index, glyph in enumerate(glyphs):
        height = int(glyph_height * rng.uniform(0.88, 1.08))
        width = height
        y = (page_height - height) // 2 + int(rng.normal(0, 5))
        placements.append((glyph, x, y, width, height))
        gap = int(rng.integers(*gap_range))
        if index in word_breaks:
            gap += int(glyph_height * 0.55)
        x += width + gap
    page = Image.new("L", (x + 40, page_height), 255)
    for glyph, px, py, width, height in placements:
        ink = (glyph.reshape(28, 28) * 255).astype(np.uint8)
        glyph_image = Image.fromarray(255 - ink).resize(
            (width, height), Image.LANCZOS
        )
        page.paste(glyph_image, (px, py))
    return np.asarray(page.convert("RGB"))


def evaluate_number(model, rng) -> dict:
    import tensorflow as tf

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    by_digit = {digit: np.where(y_test == digit)[0] for digit in range(10)}

    results_by_length = {}
    total_digits = correct_digits = 0
    total_numbers = exact_numbers = 0
    examples = {}
    for length in (2, 3, 4, 5, 6, 8):
        trials = 60
        exact = 0
        digit_total = digit_correct = 0
        for _ in range(trials):
            digits = [int(rng.integers(0, 10)) for _ in range(length)]
            glyphs = [
                x_test[rng.choice(by_digit[digit])].astype("float32") / 255.0
                for digit in digits
            ]
            page = compose_page(glyphs, rng)
            result = recognise_number(model, page, "Upload")
            expected = "".join(str(digit) for digit in digits)
            if result.digits == expected:
                exact += 1
            for expected_digit, reading in zip(expected, result.readings):
                digit_total += 1
                digit_correct += int(str(reading.digit) == expected_digit)
            # A length mismatch also counts the missing digits wrong.
            digit_total += abs(len(expected) - len(result.readings))
        results_by_length[str(length)] = {
            "trials": trials,
            "exact_match_rate": exact / trials,
            "per_digit_accuracy": digit_correct / digit_total,
        }
        total_numbers += trials
        exact_numbers += exact
        total_digits += digit_total
        correct_digits += digit_correct

    for text in ("2026", "12345", "9876543210"):
        glyphs = [
            x_test[rng.choice(by_digit[int(ch)])].astype("float32") / 255.0
            for ch in text
        ]
        result = recognise_number(model, compose_page(glyphs, rng), "Upload")
        examples[text] = {"read_as": result.digits, "words": result.words}

    return {
        "samples": total_numbers,
        "lengths": "2, 3, 4, 5, 6 and 8 digits, 60 numbers each",
        "per_digit_accuracy": correct_digits / total_digits,
        "exact_match_rate": exact_numbers / total_numbers,
        "by_length": results_by_length,
        "examples": examples,
        "method": "MNIST test digits composed into separated numbers "
        "on a page, segmented and read by the digit CNN",
    }


def evaluate_words(model, rng) -> dict:
    _, _, x_test, y_test = load_emnist_letters()
    by_letter = {
        letter: np.where(y_test == index)[0]
        for index, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    }
    words = ["MUHAMMAD AKHTAR", "HELLO", "COMPUTER", "TWENTY FIVE"]
    per_word = {}
    total_letters = correct_letters = 0
    total_trials = exact_trials = 0
    for word in words:
        trials = 25
        exact = 0
        letter_total = letter_correct = 0
        last_reading = ""
        for _ in range(trials):
            glyphs = []
            breaks = set()
            letters_only = word.replace(" ", "")
            position = 0
            for character in word:
                if character == " ":
                    breaks.add(position - 1)
                    continue
                glyphs.append(
                    x_test[rng.choice(by_letter[character])].reshape(28, 28)
                )
                position += 1
            page = compose_page(glyphs, rng, word_breaks=breaks)
            result = recognise_text(model, page, "Upload")
            last_reading = result.text
            if result.text == word:
                exact += 1
            for expected, reading in zip(letters_only, result.readings):
                letter_total += 1
                letter_correct += int(reading.letter == expected)
            letter_total += abs(len(letters_only) - len(result.readings))
        per_word[word] = {
            "trials": trials,
            "exact_match_rate": exact / trials,
            "per_letter_accuracy": letter_correct / letter_total,
            "example_reading": last_reading,
        }
        total_trials += trials
        exact_trials += exact
        total_letters += letter_total
        correct_letters += letter_correct
    return {
        "samples": total_trials,
        "per_letter_accuracy": correct_letters / total_letters,
        "exact_match_rate": exact_trials / total_trials,
        "per_word": per_word,
        "method": "held-out EMNIST test letters composed into "
        "separated capital-letter words on a page",
    }


# Hand-drawn style sign strokes in a unit box (x right, y down).
SIGN_STROKES = {
    "+": [[(0.5, 0.12), (0.5, 0.88)], [(0.12, 0.5), (0.88, 0.5)]],
    "-": [[(0.12, 0.5), (0.88, 0.5)]],
    "=": [[(0.14, 0.36), (0.86, 0.36)], [(0.14, 0.64), (0.86, 0.64)]],
    "%": [
        [(0.30, 0.14), (0.42, 0.22), (0.40, 0.36), (0.26, 0.40), (0.18, 0.30), (0.24, 0.16), (0.30, 0.14)],
        [(0.78, 0.10), (0.22, 0.90)],
        [(0.70, 0.60), (0.82, 0.68), (0.80, 0.82), (0.66, 0.86), (0.58, 0.76), (0.64, 0.62), (0.70, 0.60)],
    ],
    "@": [
        [(0.68, 0.30), (0.50, 0.16), (0.28, 0.28), (0.20, 0.52), (0.30, 0.76), (0.55, 0.84), (0.76, 0.74), (0.82, 0.50), (0.74, 0.34), (0.58, 0.34), (0.50, 0.48), (0.52, 0.64), (0.66, 0.66), (0.74, 0.56)],
    ],
    "#": [
        [(0.36, 0.10), (0.30, 0.90)],
        [(0.68, 0.10), (0.62, 0.90)],
        [(0.12, 0.38), (0.88, 0.34)],
        [(0.12, 0.66), (0.88, 0.62)],
    ],
    "$": [
        [(0.66, 0.22), (0.48, 0.12), (0.30, 0.24), (0.32, 0.40), (0.62, 0.52), (0.70, 0.66), (0.52, 0.84), (0.30, 0.76)],
        [(0.50, 0.06), (0.50, 0.94)],
    ],
    "?": [
        [(0.30, 0.28), (0.44, 0.14), (0.64, 0.20), (0.68, 0.38), (0.52, 0.52), (0.50, 0.66)],
        [(0.50, 0.84), (0.51, 0.86)],
    ],
    "!": [[(0.50, 0.12), (0.50, 0.66)], [(0.50, 0.84), (0.51, 0.86)]],
    "*": [
        [(0.50, 0.14), (0.50, 0.86)],
        [(0.18, 0.32), (0.82, 0.68)],
        [(0.82, 0.32), (0.18, 0.68)],
    ],
    "/": [[(0.72, 0.10), (0.28, 0.90)]],
    ".": [[(0.50, 0.82), (0.52, 0.84)]],
    ",": [[(0.54, 0.70), (0.46, 0.88)]],
    ":": [[(0.50, 0.30), (0.51, 0.32)], [(0.50, 0.68), (0.51, 0.70)]],
    ";": [[(0.50, 0.28), (0.51, 0.30)], [(0.54, 0.62), (0.46, 0.84)]],
    "(": [[(0.66, 0.10), (0.44, 0.28), (0.36, 0.50), (0.44, 0.72), (0.66, 0.90)]],
    ")": [[(0.34, 0.10), (0.56, 0.28), (0.64, 0.50), (0.56, 0.72), (0.34, 0.90)]],
}


def draw_strokes(strokes, rng, size=420, width=None) -> np.ndarray:
    """Render pen strokes with jitter, like a mouse-drawn sign."""
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    scale = rng.uniform(0.82, 1.0)
    offset_x = (1 - scale) / 2 + rng.normal(0, 0.015)
    offset_y = (1 - scale) / 2 + rng.normal(0, 0.015)
    pen = width or int(rng.integers(11, 20))
    for stroke in strokes:
        points = [
            (
                (offset_x + x * scale + rng.normal(0, 0.006)) * size,
                (offset_y + y * scale + rng.normal(0, 0.006)) * size,
            )
            for x, y in stroke
        ]
        if len(points) == 2 and abs(points[0][0] - points[1][0]) < 12 and abs(
            points[0][1] - points[1][1]
        ) < 12:
            # A dot: draw a filled circle of pen width.
            cx, cy = points[0]
            radius = pen * 0.75
            draw.ellipse(
                [cx - radius, cy - radius, cx + radius, cy + radius],
                fill=(24, 34, 56),
            )
        else:
            draw.line(points, fill=(24, 34, 56), width=pen, joint="curve")
            for cx, cy in (points[0], points[-1]):
                radius = pen / 2
                draw.ellipse(
                    [cx - radius, cy - radius, cx + radius, cy + radius],
                    fill=(24, 34, 56),
                )
    return np.asarray(image)


def evaluate_signs(model, rng) -> dict:
    per_sign = {}
    total = correct = 0
    for sign in SIGNS:
        trials = 30
        hits = 0
        for _ in range(trials):
            page = draw_strokes(SIGN_STROKES[sign], rng)
            result = recognise_sign(model, page, "Upload")
            hits += int(result.sign == sign)
        per_sign[sign] = {"trials": trials, "accuracy": hits / trials}
        total += trials
        correct += hits
    return {
        "samples": total,
        "accuracy": correct / total,
        "per_sign": per_sign,
        "method": "hand-drawn style pen-stroke samples with jitter "
        "and thickness variation, 30 per sign",
    }


def _pattern_ink(rng, style: str) -> np.ndarray:
    """Synthetic signature pattern with realistic variation."""
    ink = np.zeros((180, 560), dtype=np.float32)
    scale_x = rng.uniform(0.88, 1.12)
    scale_y = rng.uniform(0.85, 1.15)
    shift_x = rng.normal(0, 9)
    shift_y = rng.normal(0, 6)
    thickness = int(rng.integers(3, 6))
    if style == "loop":
        t = np.linspace(0, 4.2 * np.pi, 1000)
        x = 80 + t * 27 * scale_x + shift_x + rng.normal(0, 2.2, len(t))
        y = 92 + 44 * scale_y * np.sin(t) * np.exp(-t / 14) + shift_y
        y = y + rng.normal(0, 2.2, len(t))
        # Underline flourish.
        flourish_x = np.linspace(90, 470, 300) * scale_x + shift_x
        flourish_y = 148 + 8 * np.sin(flourish_x / 60) + shift_y
        x = np.concatenate([x, flourish_x])
        y = np.concatenate([y, flourish_y])
    elif style == "zigzag":
        x = np.linspace(70, 480, 1000) * scale_x + shift_x
        y = 92 + 48 * scale_y * np.sign(np.sin(x / 27.0)) + shift_y
        y = y + rng.normal(0, 2.2, len(x))
    else:  # "blocks": separate letter-like boxes, a different hand
        x_parts, y_parts = [], []
        for start in (80, 190, 300, 410):
            box_x = [start, start + 70, start + 70, start, start]
            box_y = [50, 50, 140, 140, 50]
            for (x1, y1), (x2, y2) in zip(
                zip(box_x, box_y), zip(box_x[1:], box_y[1:])
            ):
                segment = np.linspace(0, 1, 160)
                x_parts.append((x1 + (x2 - x1) * segment) * scale_x + shift_x)
                y_parts.append((y1 + (y2 - y1) * segment) * scale_y + shift_y)
        x = np.concatenate(x_parts) + rng.normal(0, 2.0, sum(len(p) for p in x_parts))
        y = np.concatenate(y_parts) + rng.normal(0, 2.0, sum(len(p) for p in y_parts))
    for px, py in zip(x, y):
        ix, iy = int(px), int(py)
        ink[
            max(0, iy - thickness) : iy + thickness + 1,
            max(0, ix - thickness) : ix + thickness + 1,
        ] = 255.0
    return ink


def evaluate_signature(rng) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        samples = [_pattern_ink(rng, "loop") for _ in range(5)]
        save_enrollment("Muhammad Akhtar", samples, directory=Path(directory))
        genuine = [
            verify_signature(_pattern_ink(rng, "loop"), directory=Path(directory))
            for _ in range(20)
        ]
        different = [
            verify_signature(
                _pattern_ink(rng, style), directory=Path(directory)
            )
            for style in ("zigzag", "blocks")
            for _ in range(10)
        ]
    genuine_scores = [result.similarity for result in genuine]
    different_scores = [result.similarity for result in different]
    return {
        "threshold": MATCH_THRESHOLD,
        "genuine_trials": len(genuine_scores),
        "genuine_similarity_min": min(genuine_scores),
        "genuine_similarity_mean": float(np.mean(genuine_scores)),
        "genuine_matched": sum(result.matched for result in genuine),
        "different_trials": len(different_scores),
        "different_similarity_max": max(different_scores),
        "different_similarity_mean": float(np.mean(different_scores)),
        "different_matched": sum(result.matched for result in different),
        "method": "synthetic signature-like patterns with scale, "
        "shift, thickness and jitter variation; enrolled 5 samples, "
        "20 genuine variations, 20 clearly different patterns. "
        "Similarity scores only, not an accuracy claim.",
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=["number", "words", "signs", "signature", "all"],
        default="all",
    )
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    print("Loading models...")
    digit_model = load_model() if args.only in ("number", "all") else None
    letters_model = load_letters_model() if args.only in ("words", "all") else None
    signs_model = load_signs_model() if args.only in ("signs", "all") else None

    report_path = PROJECT_ROOT / "reports" / "hybrid_evaluation.json"
    report = {}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}
    report["evaluated_at"] = datetime.now().isoformat(timespec="seconds")

    if args.only in ("number", "all"):
        print("Evaluating number mode...")
        number = evaluate_number(digit_model, rng)
        print(
            f"  per-digit {number['per_digit_accuracy'] * 100:.2f}%  "
            f"exact-match {number['exact_match_rate'] * 100:.2f}%"
        )
        report["number"] = number
        update_metrics("number", number)
    if args.only in ("words", "all"):
        print("Evaluating English words mode...")
        words = evaluate_words(letters_model, rng)
        print(
            f"  per-letter {words['per_letter_accuracy'] * 100:.2f}%  "
            f"exact-text {words['exact_match_rate'] * 100:.2f}%"
        )
        report["words"] = words
        update_metrics("words_evaluation", words)
    if args.only in ("signs", "all"):
        print("Evaluating signs mode...")
        signs = evaluate_signs(signs_model, rng)
        print(f"  hand-drawn style accuracy {signs['accuracy'] * 100:.2f}%")
        report["signs_hand_drawn"] = signs
        update_metrics("signs_hand_drawn", signs)
    if args.only in ("signature", "all"):
        print("Evaluating signature pattern...")
        signature = evaluate_signature(rng)
        print(
            f"  genuine {signature['genuine_matched']}/{signature['genuine_trials']} matched, "
            f"different {signature['different_matched']}/{signature['different_trials']} matched"
        )
        report["signature"] = signature
        update_metrics("signature", signature)

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "hybrid_evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Wrote {reports_dir / 'hybrid_evaluation.json'}")


if __name__ == "__main__":
    main()
