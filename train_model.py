"""Train the InkSight CNN on the MNIST handwritten digit dataset.

Usage:
    python train_model.py            # default 22 epochs
    python train_model.py --epochs 8

Writes:
    model/inksight_cnn.keras   the trained model the app loads
    model/metrics.json         real test accuracy and training details
    reports/training_history.png
    reports/sample_predictions.png
    reports/confusion_matrix.png
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "model"
REPORTS_DIR = PROJECT_ROOT / "reports"

SEED = 42


def load_data():
    """Load MNIST and normalise pixels to 0.0-1.0."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    return (x_train, y_train), (x_test, y_test)


def build_model(epochs: int = 22, steps_per_epoch: int = 422) -> tf.keras.Model:
    """A deeper CNN with augmentation for real canvas drawings.

    The augmentation layers only act during training. Small shifts,
    rotations, and zooms teach the network that a digit does not have
    to sit perfectly in the middle to still be that digit. An extra first-block convolution, global average pooling,
    label smoothing,
    and a cosine learning-rate decay push MNIST test accuracy above
    the earlier compact model (98.89%) while staying small enough
    for a normal CPU.
    """
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0012,
        decay_steps=max(1, epochs * steps_per_epoch),
        alpha=0.02,
    )
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.RandomTranslation(0.10, 0.10, seed=SEED),
            tf.keras.layers.RandomRotation(0.04, seed=SEED),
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
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
        name="inksight_cnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def save_training_chart(history: tf.keras.callbacks.History) -> None:
    epochs = range(1, len(history.history["accuracy"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history.history["accuracy"], label="Training")
    axes[0].plot(epochs, history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy by epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history.history["loss"], label="Training")
    axes[1].plot(epochs, history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss by epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "training_history.png", dpi=150)
    plt.close(figure)


def save_sample_predictions(model, x_test, y_test, count: int = 20) -> None:
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(x_test), size=count, replace=False)
    probabilities = model.predict(x_test[indices], verbose=0)
    predicted = np.argmax(probabilities, axis=1)

    figure, axes = plt.subplots(4, 5, figsize=(10, 8))
    for axis, index, guess in zip(axes.flat, indices, predicted):
        axis.imshow(x_test[index].reshape(28, 28), cmap="gray_r")
        correct = guess == y_test[index]
        axis.set_title(
            f"True {y_test[index]} · Pred {guess}",
            color="#23745c" if correct else "#c0392b",
            fontsize=10,
        )
        axis.axis("off")
    figure.suptitle("Sample predictions on unseen MNIST test images")
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "sample_predictions.png", dpi=150)
    plt.close(figure)


def save_confusion_matrix(y_true, y_pred) -> None:
    matrix = np.zeros((10, 10), dtype=int)
    for true_digit, predicted_digit in zip(y_true, y_pred):
        matrix[true_digit, predicted_digit] += 1

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(10))
    axis.set_yticks(range(10))
    axis.set_xlabel("Predicted digit")
    axis.set_ylabel("True digit")
    axis.set_title("Confusion matrix - MNIST test set")
    for row in range(10):
        for col in range(10):
            if matrix[row, col] > 0:
                axis.text(
                    col,
                    row,
                    str(matrix[row, col]),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if matrix[row, col] > 400 else "#182238",
                )
    figure.colorbar(image, ax=axis, shrink=0.85)
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the InkSight CNN.")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_data()
    print(f"Training images: {len(x_train):,}   Test images: {len(x_test):,}")

    steps = int(len(x_train) * 0.9) // args.batch_size
    model = build_model(epochs=args.epochs, steps_per_epoch=steps)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=6, restore_best_weights=True
        ),
    ]
    history = model.fit(
        x_train,
        tf.keras.utils.to_categorical(y_train, 10),
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(
        x_test, tf.keras.utils.to_categorical(y_test, 10), verbose=0
    )
    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    model_path = MODEL_DIR / "inksight_cnn.keras"
    model.save(model_path)
    print(f"Model saved to {model_path}")

    metrics = {
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "epochs_trained": len(history.history["accuracy"]),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "dataset": "MNIST",
        "architecture": "CNN: Conv32x2 -> Conv64 -> Conv128 -> GlobalAveragePooling -> Dense256 -> Softmax10",
        "augmentation": "random shift, rotation, zoom, label smoothing, cosine learning-rate decay",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Metrics saved to {MODEL_DIR / 'metrics.json'}")

    probabilities = model.predict(x_test, verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    save_training_chart(history)
    save_sample_predictions(model, x_test, y_test)
    save_confusion_matrix(y_test, predicted)
    print(f"Charts saved in {REPORTS_DIR}")


if __name__ == "__main__":
    main()
