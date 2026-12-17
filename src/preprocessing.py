"""Turn a freehand canvas drawing into the 28x28 image the CNN was trained on.

MNIST digits sit in the middle of a 28x28 frame, roughly 20x20 pixels,
white ink on a black background. A drawing on our canvas is the opposite:
black ink, anywhere on a large white board, at any size. This module
bridges that gap:

1. Extract the ink (darkness) from the canvas image.
2. Reject an empty or near-empty canvas.
3. Crop to the ink's bounding box.
4. Scale the crop into a 20x20 box, keeping its shape.
5. Centre it in a 28x28 frame and align by centre of mass,
   the same way MNIST itself was centred.
6. Normalise pixel values to the 0.0-1.0 range.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

# A canvas with fewer ink pixels than this is treated as empty. A real
# digit stroke at our brush sizes covers thousands of pixels; a stray
# click covers almost none.
MIN_INK_PIXELS = 60

# Ink is anything clearly darker than the white board.
INK_THRESHOLD = 48


class EmptyCanvasError(ValueError):
    """Raised when the canvas holds no usable drawing."""


class NoDigitFoundError(ValueError):
    """Raised when a camera/uploaded photo holds no readable digit."""


def extract_ink(canvas_image: np.ndarray) -> np.ndarray:
    """Return a grayscale 'ink' array: 255 where the pen drew, 0 elsewhere.

    Accepts the RGBA array the drawable-canvas component returns, but also
    plain RGB or grayscale arrays, which keeps the function easy to test.
    """
    if canvas_image is None:
        raise EmptyCanvasError("No drawing was received from the canvas.")

    image = np.asarray(canvas_image)
    if image.size == 0:
        raise EmptyCanvasError("The canvas is empty.")

    if image.ndim == 3 and image.shape[2] >= 3:
        rgb = image[:, :, :3].astype(np.float32)
        # Standard luminance weights.
        grey = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        if image.shape[2] == 4:
            # Fully transparent pixels are board, not ink, whatever colour
            # values they happen to carry.
            alpha = image[:, :, 3].astype(np.float32) / 255.0
            grey = grey * alpha + 255.0 * (1.0 - alpha)
    elif image.ndim == 2:
        grey = image.astype(np.float32)
    else:
        raise EmptyCanvasError("The canvas image could not be read.")

    ink = 255.0 - grey
    ink[ink < INK_THRESHOLD] = 0.0
    return ink


def _shift(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift an image by whole pixels, filling the gap with zeros."""
    height, width = image.shape
    shifted = np.zeros_like(image)
    src_y = slice(max(0, -dy), height - max(0, dy))
    dst_y = slice(max(0, dy), height - max(0, -dy))
    src_x = slice(max(0, -dx), width - max(0, dx))
    dst_x = slice(max(0, dx), width - max(0, -dx))
    shifted[dst_y, dst_x] = image[src_y, src_x]
    return shifted


def preprocess_canvas(canvas_image: np.ndarray) -> np.ndarray:
    """Convert a canvas drawing to a normalised (28, 28) float32 array.

    Raises EmptyCanvasError when there is nothing meaningful to predict.
    """
    ink = extract_ink(canvas_image)

    if int((ink > 0).sum()) < MIN_INK_PIXELS:
        raise EmptyCanvasError(
            "The canvas looks empty. Draw one digit from 0 to 9, "
            "then press Predict digit."
        )
    return _to_mnist_frame(ink)


def _to_mnist_frame(ink: np.ndarray) -> np.ndarray:
    """Crop ink to its bounding box and centre it in a 28x28 frame.

    Shared by the canvas and camera pipelines so both kinds of input
    reach the model in exactly the same format.
    """
    ink_mask = ink > 0

    rows = np.any(ink_mask, axis=1)
    cols = np.any(ink_mask, axis=0)
    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(cols)[0][[0, -1]]

    # A small margin keeps anti-aliased stroke edges from being clipped.
    margin = 6
    top = max(0, top - margin)
    left = max(0, left - margin)
    bottom = min(ink.shape[0] - 1, bottom + margin)
    right = min(ink.shape[1] - 1, right + margin)
    crop = ink[top : bottom + 1, left : right + 1]

    # Scale the longer side to 20 pixels, as in MNIST, keeping the shape.
    crop_height, crop_width = crop.shape
    scale = 20.0 / max(crop_height, crop_width)
    new_height = max(1, round(crop_height * scale))
    new_width = max(1, round(crop_width * scale))
    resized = Image.fromarray(crop.astype(np.uint8)).resize(
        (new_width, new_height), Image.LANCZOS
    )

    frame = np.zeros((28, 28), dtype=np.float32)
    y_offset = (28 - new_height) // 2
    x_offset = (28 - new_width) // 2
    frame[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = (
        np.asarray(resized, dtype=np.float32)
    )

    # Align the centre of mass with the frame centre, like MNIST.
    total = frame.sum()
    if total > 0:
        yy, xx = np.mgrid[0:28, 0:28]
        centre_y = float((frame * yy).sum() / total)
        centre_x = float((frame * xx).sum() / total)
        frame = _shift(
            frame,
            int(round(13.5 - centre_y)),
            int(round(13.5 - centre_x)),
        )

    return (frame / 255.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Camera / uploaded photo pipeline
# ---------------------------------------------------------------------------

RETAKE_TIPS = (
    "Write ONE big digit with a dark marker or pen on plain white paper, "
    "hold it in the centre of the frame in good light, and fill most of "
    "the photo with the digit."
)


def _to_grey(image) -> np.ndarray:
    """Accept a PIL image or an array; return a float32 grayscale array."""
    if isinstance(image, Image.Image):
        grey = np.asarray(image.convert("L"), dtype=np.float32)
    else:
        array = np.asarray(image)
        if array.ndim == 3 and array.shape[2] >= 3:
            rgb = array[:, :, :3].astype(np.float32)
            grey = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        elif array.ndim == 2:
            grey = array.astype(np.float32)
        else:
            raise NoDigitFoundError("That photo could not be read. " + RETAKE_TIPS)
    if grey.size == 0 or min(grey.shape) < 40:
        raise NoDigitFoundError("That photo is too small to read. " + RETAKE_TIPS)
    return grey


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Label connected ink regions (8-connectivity) without OpenCV.

    Returns a label image and, per label, its pixel count and bounding
    box. Only ink pixels are visited, so this stays fast on photos.
    """
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    components: list[dict] = []
    ink_rows, ink_cols = np.where(mask)
    ink_set = set(zip(ink_rows.tolist(), ink_cols.tolist()))

    for start in list(ink_set):
        if labels[start] != 0:
            continue
        label = len(components) + 1
        stack = [start]
        labels[start] = label
        pixels = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    neighbour = (y + dy, x + dx)
                    if neighbour in ink_set and labels[neighbour] == 0:
                        labels[neighbour] = label
                        stack.append(neighbour)
        ys = [p[0] for p in pixels]
        xs = [p[1] for p in pixels]
        components.append(
            {
                "label": label,
                "area": len(pixels),
                "top": min(ys),
                "bottom": max(ys),
                "left": min(xs),
                "right": max(xs),
            }
        )
    return labels, components


def preprocess_photo(image) -> np.ndarray:
    """Convert a camera/uploaded photo of a digit to a (28, 28) frame.

    The digit should be dark ink on plain light paper. Uneven lighting
    is handled by comparing each pixel with a heavily blurred copy of
    the photo (the paper background), instead of one fixed threshold.
    Small specks and long border artefacts (table edges, paper borders)
    are removed by keeping only sizeable connected ink regions.

    Raises NoDigitFoundError with retake advice when no readable digit
    is present - a blank, too-dark, or cluttered photo must never be
    forced into a confident wrong answer.
    """
    grey = _to_grey(image)

    # Work at a bounded size: fast, and plenty for a 28x28 result.
    pil_grey = Image.fromarray(grey.astype(np.uint8))
    pil_grey.thumbnail((900, 900), Image.LANCZOS)
    grey = np.asarray(pil_grey, dtype=np.float32)
    height, width = grey.shape

    if float(grey.mean()) < 45:
        raise NoDigitFoundError(
            "That photo is too dark to read. Move to brighter light. "
            + RETAKE_TIPS
        )
    if float(grey.std()) < 8:
        raise NoDigitFoundError(
            "No digit could be found in that photo - it looks blank. "
            + RETAKE_TIPS
        )

    # Background = blurred photo. Ink is where the photo is clearly
    # darker than its own background, which survives shadows and
    # uneven light far better than a single global threshold.
    background = np.asarray(
        pil_grey.filter(ImageFilter.GaussianBlur(radius=28)), dtype=np.float32
    )
    darkness = background - grey
    ink_mask = darkness > 38

    # Ignore the outermost frame, where photo borders live.
    frame = max(2, int(0.015 * min(height, width)))
    ink_mask[:frame, :] = False
    ink_mask[-frame:, :] = False
    ink_mask[:, :frame] = False
    ink_mask[:, -frame:] = False

    ink_fraction = float(ink_mask.mean())
    if ink_fraction < 0.0015:
        raise NoDigitFoundError(
            "No digit could be found in that photo. " + RETAKE_TIPS
        )
    if ink_fraction > 0.45:
        raise NoDigitFoundError(
            "That photo is too dark or too cluttered to read one digit. "
            + RETAKE_TIPS
        )

    labels, components = _label_components(ink_mask)
    if not components:
        raise NoDigitFoundError("No digit could be found in that photo. " + RETAKE_TIPS)

    def is_border_artefact(component: dict) -> bool:
        spans_width = (component["right"] - component["left"]) > 0.92 * width
        spans_height = (component["bottom"] - component["top"]) > 0.92 * height
        touches_border = (
            component["top"] <= frame + 1
            or component["left"] <= frame + 1
            or component["bottom"] >= height - frame - 2
            or component["right"] >= width - frame - 2
        )
        return touches_border and (spans_width or spans_height)

    candidates = [c for c in components if not is_border_artefact(c)]
    if not candidates:
        candidates = components

    largest = max(c["area"] for c in candidates)
    if largest < 120:
        raise NoDigitFoundError(
            "The digit in that photo is too small or too faint. "
            "Move closer and use a thicker, darker pen. " + RETAKE_TIPS
        )

    # Keep the main stroke plus any sizeable broken-off parts of it
    # (a pen stroke can break into two pieces); drop specks and noise.
    keep_labels = {
        c["label"] for c in candidates if c["area"] >= max(90, 0.18 * largest)
    }
    keep_mask = np.isin(labels, list(keep_labels))

    ink = np.where(keep_mask, np.clip(darkness * 2.2, 0, 255), 0.0)
    return _to_mnist_frame(ink.astype(np.float32))
