"""Train the hybrid models: English letters and signs.

Usage:
    python train_hybrid_models.py                 # letters + signs
    python train_hybrid_models.py --only letters
    python train_hybrid_models.py --only signs

Writes:
    model/letters_cnn.keras    26-class capital-letter CNN
    model/signs_cnn.keras      sign CNN (see src/hybrid_signs.py)
    model/hybrid_metrics.json  real measured test results per mode
    reports/hybrid_training.png

Letters data: EMNIST Letters from NIST (real handwriting, upper and
lower case merged into 26 classes). The 536 MB EMNIST archive is
downloaded once into data_cache/ (git-ignored, never shipped) and
only the letters split is used. No account or API key is needed.

Signs data: there is no public handwritten-signs dataset like
MNIST, so sign images are rendered from fonts and then varied the
way handwriting varies: rotation, shear, uneven scaling, stroke
thickness, blur, and noise. Accuracy is measured on fonts that were
NOT used for training when they are available on the machine, which
is a stricter test than same-font samples. The metrics file records
exactly which fonts were held out.
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.hybrid_common import to_model_frame
from src.hybrid_signs import SIGNS

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "model"
REPORTS_DIR = PROJECT_ROOT / "reports"
CACHE_DIR = PROJECT_ROOT / "data_cache" / "emnist"
EMNIST_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
SEED = 42


def build_cnn(classes: int, epochs: int, steps_per_epoch: int) -> tf.keras.Model:
    """Same family as the digit CNN, sized for letters/signs."""
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0012,
        decay_steps=max(1, epochs * steps_per_epoch),
        alpha=0.02,
    )
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.RandomTranslation(0.10, 0.10, seed=SEED),
            tf.keras.layers.RandomRotation(0.025, seed=SEED),
            tf.keras.layers.RandomZoom(0.12, seed=SEED),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.10),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.40),
            tf.keras.layers.Dense(classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.03),
        metrics=["accuracy"],
    )
    return model


def update_metrics(section: str, values: dict) -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / "hybrid_metrics.json"
    metrics = {}
    if path.exists():
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metrics = {}
    metrics[section] = values
    metrics["updated_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Metrics updated: {path} [{section}]")


# ---------------------------------------------------------------------------
# Letters (EMNIST)
# ---------------------------------------------------------------------------


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        assert magic == 2051, f"bad image file {path}"
        data = np.frombuffer(handle.read(), dtype=np.uint8)
    images = data.reshape(count, rows, cols)
    # EMNIST stores images transposed compared with MNIST.
    return np.transpose(images, (0, 2, 1)).copy()


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        assert magic == 2049, f"bad label file {path}"
        return np.frombuffer(handle.read(), dtype=np.uint8).copy()


def load_emnist_letters():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    names = [
        "emnist-letters-train-images-idx3-ubyte.gz",
        "emnist-letters-train-labels-idx1-ubyte.gz",
        "emnist-letters-test-images-idx3-ubyte.gz",
        "emnist-letters-test-labels-idx1-ubyte.gz",
    ]
    if not all((CACHE_DIR / name).exists() for name in names):
        archive = CACHE_DIR / "emnist_gzip.zip"
        if not archive.exists():
            print(f"Downloading EMNIST from {EMNIST_URL} (about 536 MB)...")
            urllib.request.urlretrieve(EMNIST_URL, archive)
        with zipfile.ZipFile(archive) as bundle:
            for name in names:
                target = CACHE_DIR / name
                target.write_bytes(bundle.read(f"gzip/{name}"))
    x_train = _read_idx_images(CACHE_DIR / names[0]).astype("float32") / 255.0
    y_train = _read_idx_labels(CACHE_DIR / names[1]).astype("int64") - 1
    x_test = _read_idx_images(CACHE_DIR / names[2]).astype("float32") / 255.0
    y_test = _read_idx_labels(CACHE_DIR / names[3]).astype("int64") - 1
    return (
        x_train.reshape(-1, 28, 28, 1),
        y_train,
        x_test.reshape(-1, 28, 28, 1),
        y_test,
    )


def train_letters(epochs: int) -> dict:
    x_train, y_train, x_test, y_test = load_emnist_letters()
    print(f"EMNIST letters: {len(x_train):,} train, {len(x_test):,} test")
    steps = int(len(x_train) * 0.92) // 128
    model = build_cnn(26, epochs, steps)
    history = model.fit(
        x_train,
        tf.keras.utils.to_categorical(y_train, 26),
        epochs=epochs,
        batch_size=128,
        validation_split=0.08,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=5, restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                MODEL_DIR / "letters_cnn.keras",
                monitor="val_accuracy",
                save_best_only=True,
            ),
        ],
        verbose=2,
    )
    test_loss, test_accuracy = model.evaluate(
        x_test, tf.keras.utils.to_categorical(y_test, 26), verbose=0
    )
    print(f"Letters test accuracy: {test_accuracy * 100:.2f}%")
    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_DIR / "letters_cnn.keras")
    values = {
        "dataset": "EMNIST Letters (NIST), upper/lower case merged, 26 classes",
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "epochs_trained": len(history.history["accuracy"]),
        "architecture": "CNN: Conv32x2 -> Conv64 -> Conv128 -> GlobalAveragePooling -> Dense256 -> Softmax26",
        "limit": "Separated capital letters. Joined/cursive writing is not supported.",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    update_metrics("letters", values)
    return {"history": history.history, "values": values}


# ---------------------------------------------------------------------------
# Signs (rendered fonts + handwriting-style variation)
# ---------------------------------------------------------------------------


def _matplotlib_font(name: str) -> Path:
    return Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name


TRAIN_FONT_FILES = [
    "DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans-Oblique.ttf",
    "DejaVuSans-BoldOblique.ttf",
    "DejaVuSerif.ttf",
    "DejaVuSerif-Bold.ttf",
    "DejaVuSerif-Italic.ttf",
    "DejaVuSansMono.ttf",
    "DejaVuSansMono-Bold.ttf",
]

# Fonts never used for training, when present on the machine. These
# make the signs test stricter than same-font samples.
HELD_OUT_FONT_PATHS = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/cour.ttf",
]


def render_sign(sign: str, font_path: Path, rng: np.random.Generator) -> np.ndarray:
    """One sign image in model format, varied like handwriting."""
    size = 180
    image = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(image)
    font_size = int(rng.integers(78, 132))
    font = ImageFont.truetype(str(font_path), font_size)
    stroke = int(rng.choice([0, 0, 1, 1, 2, 3]))
    box = draw.textbbox((0, 0), sign, font=font, stroke_width=stroke)
    width = box[2] - box[0]
    height = box[3] - box[1]
    x = (size - width) / 2 - box[0] + rng.normal(0, 7)
    y = (size - height) / 2 - box[1] + rng.normal(0, 7)
    draw.text((x, y), sign, font=font, fill=0, stroke_width=stroke, stroke_fill=0)

    # Uneven scaling and shear, the way a hand stretches a sign.
    scale_x = float(rng.uniform(0.78, 1.28))
    scale_y = float(rng.uniform(0.78, 1.28))
    image = image.resize(
        (max(20, int(size * scale_x)), max(20, int(size * scale_y))),
        Image.LANCZOS,
    )
    canvas = Image.new("L", (size, size), 255)
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    shear = float(rng.uniform(-0.22, 0.22))
    canvas = canvas.transform(
        (size, size),
        Image.AFFINE,
        (1, shear, -shear * size / 2, 0, 1, 0),
        resample=Image.BILINEAR,
        fillcolor=255,
    )
    canvas = canvas.rotate(
        float(rng.uniform(-14, 14)), resample=Image.BILINEAR, fillcolor=255
    )

    ink = 255.0 - np.asarray(canvas, dtype=np.float32)
    # Stroke thickness variation.
    choice = rng.random()
    if choice < 0.30:
        ink = np.asarray(
            Image.fromarray(ink.astype(np.uint8)).filter(ImageFilter.MaxFilter(3)),
            dtype=np.float32,
        )
    elif choice < 0.45:
        ink = np.asarray(
            Image.fromarray(ink.astype(np.uint8)).filter(ImageFilter.MinFilter(3)),
            dtype=np.float32,
        )
    if rng.random() < 0.5:
        ink = np.asarray(
            Image.fromarray(ink.astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 1.3)))
            ),
            dtype=np.float32,
        )
    ink[ink < 48] = 0.0
    # A few noise specks, like paper dust in a photo.
    if rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 14))):
            ink[int(rng.integers(0, size)), int(rng.integers(0, size))] = 255.0
    return to_model_frame(ink)


def make_sign_dataset(
    font_paths: list[Path], per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for class_index, sign in enumerate(SIGNS):
        for _ in range(per_class):
            font_path = font_paths[int(rng.integers(0, len(font_paths)))]
            images.append(render_sign(sign, font_path, rng))
            labels.append(class_index)
    order = rng.permutation(len(labels))
    x = np.stack(images)[order].reshape(-1, 28, 28, 1).astype("float32")
    y = np.asarray(labels, dtype="int64")[order]
    return x, y


def train_signs(epochs: int) -> dict:
    train_fonts = [
        _matplotlib_font(name)
        for name in TRAIN_FONT_FILES
        if _matplotlib_font(name).exists()
    ]
    held_out_fonts = [Path(path) for path in HELD_OUT_FONT_PATHS if Path(path).exists()]
    print(f"Sign training fonts: {[path.name for path in train_fonts]}")
    print(f"Held-out test fonts: {[path.name for path in held_out_fonts]}")

    x_train, y_train = make_sign_dataset(train_fonts, per_class=2600, seed=SEED)
    if held_out_fonts:
        x_test, y_test = make_sign_dataset(held_out_fonts, per_class=300, seed=777)
        test_description = (
            "rendered signs from held-out fonts "
            f"({', '.join(path.name for path in held_out_fonts)}), "
            "never used in training, with handwriting-style variation"
        )
    else:
        x_test, y_test = make_sign_dataset(train_fonts, per_class=300, seed=777)
        test_description = (
            "rendered signs from the training fonts with a different "
            "random seed (no held-out fonts were available)"
        )
    print(f"Signs: {len(x_train):,} train, {len(x_test):,} test")

    steps = int(len(x_train) * 0.92) // 128
    model = build_cnn(len(SIGNS), epochs, steps)
    history = model.fit(
        x_train,
        tf.keras.utils.to_categorical(y_train, len(SIGNS)),
        epochs=epochs,
        batch_size=128,
        validation_split=0.08,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=5, restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                MODEL_DIR / "signs_cnn.keras",
                monitor="val_accuracy",
                save_best_only=True,
            ),
        ],
        verbose=2,
    )
    test_loss, test_accuracy = model.evaluate(
        x_test, tf.keras.utils.to_categorical(y_test, len(SIGNS)), verbose=0
    )
    print(f"Signs test accuracy: {test_accuracy * 100:.2f}%")
    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_DIR / "signs_cnn.keras")
    values = {
        "dataset": "Rendered font signs with handwriting-style variation "
        "(rotation, shear, scaling, stroke thickness, blur, noise)",
        "signs": SIGNS,
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "test_description": test_description,
        "epochs_trained": len(history.history["accuracy"]),
        "architecture": f"CNN: Conv32x2 -> Conv64 -> Conv128 -> GlobalAveragePooling -> Dense256 -> Softmax{len(SIGNS)}",
        "limit": "One sign at a time, drawn big. No public handwritten-signs dataset exists, so training is synthetic and real handwriting can differ.",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    update_metrics("signs", values)
    return {"history": history.history, "values": values}


def save_chart(results: dict) -> None:
    if not results:
        return
    REPORTS_DIR.mkdir(exist_ok=True)
    figure, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for axis, (name, result) in zip(axes, results.items()):
        history = result["history"]
        axis.plot(history["accuracy"], label="Training")
        axis.plot(history["val_accuracy"], label="Validation")
        axis.set_title(f"{name.capitalize()} accuracy by epoch")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Accuracy")
        axis.legend()
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "hybrid_training.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train hybrid letters/signs models.")
    parser.add_argument("--only", choices=["letters", "signs", "all"], default="all")
    parser.add_argument("--epochs-letters", type=int, default=16)
    parser.add_argument("--epochs-signs", type=int, default=16)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    results = {}
    if args.only in ("letters", "all"):
        results["letters"] = train_letters(args.epochs_letters)
    if args.only in ("signs", "all"):
        results["signs"] = train_signs(args.epochs_signs)
    save_chart(results)
    print("Hybrid training complete.")


if __name__ == "__main__":
    main()
