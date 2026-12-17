"""Shared helpers for the hybrid recognition modes.

The assignment core reads ONE digit. The hybrid modes (full numbers,
English words, signs, signature pattern) need the same ink extraction
but then have to split the writing into separate characters. That
splitting lives here so every hybrid mode segments the same way:

1. Extract ink from a canvas drawing or a photo (dark pen on light
   paper, uneven light handled like the core photo pipeline).
2. Label connected ink regions.
3. Drop specks, merge parts that belong to one character (the dot of
   an "i", a broken pen stroke), and try to split characters that
   touch each other at a narrow bridge.
4. Frame each character exactly like MNIST (20x20 box centred in
   28x28), reusing the core preprocessing framing, so the digit CNN
   and the hybrid letter/sign CNNs all see the same format.

Nothing in this module imports TensorFlow, so the core digit pages
never pay for hybrid code they do not use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from src.preprocessing import (
    EmptyCanvasError,
    NoDigitFoundError,
    _label_components,
    _to_grey,
    _to_mnist_frame,
    extract_ink,
)

# Same framing as the core digit pipeline.
to_model_frame = _to_mnist_frame


class HybridInputError(ValueError):
    """Raised when hybrid input has no usable writing."""


@dataclass
class CharacterBox:
    """One separated character: its ink crop and where it sat."""

    ink: np.ndarray  # grayscale ink crop, 255 = pen, 0 = paper
    left: int
    right: int
    top: int
    bottom: int
    area: int

    @property
    def width(self) -> int:
        return self.right - self.left + 1

    @property
    def height(self) -> int:
        return self.bottom - self.top + 1

    def frame(self) -> np.ndarray:
        """The 28x28 model frame for this character."""
        return to_model_frame(self.ink.astype(np.float32))


@dataclass
class Segmentation:
    characters: list[CharacterBox] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Ink extraction
# ---------------------------------------------------------------------------


def ink_from_canvas(canvas_image) -> np.ndarray:
    """Ink array from a drawable-canvas image (255 = pen)."""
    try:
        ink = extract_ink(canvas_image)
    except EmptyCanvasError as error:
        raise HybridInputError(str(error)) from error
    if int((ink > 0).sum()) < 60:
        raise HybridInputError(
            "The page looks empty. Write clearly with the pen, then "
            "press the recognise button."
        )
    return ink


def ink_from_photo(image) -> np.ndarray:
    """Ink array from a camera/uploaded photo of writing on paper.

    Same idea as the core photo pipeline (compare with a blurred copy
    to survive uneven light), but every sizeable ink region is kept,
    because a number or a name is several characters, not one digit.
    """
    try:
        grey = _to_grey(image)
    except NoDigitFoundError as error:
        raise HybridInputError(str(error)) from error

    pil_grey = Image.fromarray(grey.astype(np.uint8))
    pil_grey.thumbnail((1400, 1400), Image.LANCZOS)
    grey = np.asarray(pil_grey, dtype=np.float32)
    height, width = grey.shape

    if float(grey.mean()) < 45:
        raise HybridInputError(
            "That photo is too dark to read. Move to brighter light, "
            "use a dark pen on plain white paper, and fill most of "
            "the photo with the writing."
        )
    if float(grey.std()) < 8:
        raise HybridInputError(
            "No writing could be found in that photo - it looks blank. "
            "Use a dark pen on plain white paper in good light."
        )

    background = np.asarray(
        pil_grey.filter(ImageFilter.GaussianBlur(radius=28)), dtype=np.float32
    )
    darkness = background - grey
    ink_mask = darkness > 38

    frame = max(2, int(0.015 * min(height, width)))
    ink_mask[:frame, :] = False
    ink_mask[-frame:, :] = False
    ink_mask[:, :frame] = False
    ink_mask[:, -frame:] = False

    ink_fraction = float(ink_mask.mean())
    if ink_fraction < 0.0012:
        raise HybridInputError(
            "No writing could be found in that photo. Use a dark pen "
            "on plain white paper in good light, closer to the camera."
        )
    if ink_fraction > 0.45:
        raise HybridInputError(
            "That photo is too dark or too cluttered to read. Plain "
            "white paper, dark pen, good light, and only the writing "
            "in the frame works best."
        )

    return np.where(ink_mask, np.clip(darkness * 2.2, 0, 255), 0.0).astype(
        np.float32
    )


def ink_from_input(image, source: str) -> np.ndarray:
    """`source` is "Drawn", "Camera", or "Upload"."""
    if source == "Drawn":
        return ink_from_canvas(image)
    return ink_from_photo(image)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def _components(ink: np.ndarray) -> list[CharacterBox]:
    mask = ink > 0
    labels, components = _label_components(mask)
    boxes = []
    for component in components:
        top, bottom = component["top"], component["bottom"]
        left, right = component["left"], component["right"]
        crop_mask = labels[top : bottom + 1, left : right + 1] == component["label"]
        crop = np.where(crop_mask, ink[top : bottom + 1, left : right + 1], 0.0)
        boxes.append(
            CharacterBox(
                ink=crop.astype(np.float32),
                left=left,
                right=right,
                top=top,
                bottom=bottom,
                area=component["area"],
            )
        )
    return boxes


def _merge_boxes(first: CharacterBox, second: CharacterBox) -> CharacterBox:
    top = min(first.top, second.top)
    bottom = max(first.bottom, second.bottom)
    left = min(first.left, second.left)
    right = max(first.right, second.right)
    canvas = np.zeros((bottom - top + 1, right - left + 1), dtype=np.float32)
    for box in (first, second):
        y = box.top - top
        x = box.left - left
        region = canvas[y : y + box.height, x : x + box.width]
        canvas[y : y + box.height, x : x + box.width] = np.maximum(region, box.ink)
    return CharacterBox(
        ink=canvas,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        area=first.area + second.area,
    )


def _x_overlap(first: CharacterBox, second: CharacterBox) -> int:
    return max(0, min(first.right, second.right) - max(first.left, second.left) + 1)


def _merge_stacked_parts(boxes: list[CharacterBox]) -> list[CharacterBox]:
    """Merge parts stacked over each other: dot of i/j, broken strokes.

    Two parts merge when their horizontal ranges overlap by at least
    40% of the narrower part and the vertical gap between them is
    small compared with the taller part. Neighbouring characters side
    by side do not overlap horizontally, so they stay separate.
    """
    changed = True
    while changed:
        changed = False
        boxes = sorted(boxes, key=lambda box: box.left)
        for index in range(len(boxes)):
            for other in range(index + 1, len(boxes)):
                first, second = boxes[index], boxes[other]
                overlap = _x_overlap(first, second)
                if overlap < 0.4 * min(first.width, second.width):
                    continue
                vertical_gap = max(
                    first.top - second.bottom, second.top - first.bottom
                )
                if vertical_gap > 0.65 * max(first.height, second.height):
                    continue
                boxes[index] = _merge_boxes(first, second)
                del boxes[other]
                changed = True
                break
            if changed:
                break
    return boxes


def _merge_close_fragments(
    boxes: list[CharacterBox], median_height: float
) -> list[CharacterBox]:
    """Merge a side fragment back into its character.

    A lowercase "k" drawn quickly often separates into a tall stem
    and a smaller diagonal part a few pixels away. Read apart, the
    stem becomes "1"/"L" and the diagonal becomes noise. Two parts
    merge only when they nearly touch, overlap vertically, one part
    is a narrow partial-height fragment inset from the top and
    bottom of the other, and the combined shape is still one
    character wide - so two real neighbouring characters (similar
    height, wider combined shape) stay separate.
    """
    changed = True
    while changed and len(boxes) >= 2:
        changed = False
        boxes = sorted(boxes, key=lambda box: box.left)
        for index in range(len(boxes) - 1):
            first, second = boxes[index], boxes[index + 1]
            gap = second.left - first.right - 1
            if gap < 0 or gap > max(4.0, 0.06 * median_height):
                continue
            overlap = min(first.bottom, second.bottom) - max(
                first.top, second.top
            ) + 1
            smaller, larger = sorted(
                (first, second), key=lambda box: box.height
            )
            if overlap < 0.5 * smaller.height:
                continue
            if smaller.height > 0.85 * larger.height:
                continue
            if min(first.width, second.width) > 0.32 * median_height:
                continue
            inset = 0.05 * median_height
            if smaller.top - larger.top < inset:
                continue
            if larger.bottom - smaller.bottom < inset:
                continue
            combined_width = max(first.right, second.right) - min(
                first.left, second.left
            ) + 1
            if combined_width > 1.05 * median_height:
                continue
            boxes[index] = _merge_boxes(first, second)
            del boxes[index + 1]
            changed = True
            break
    return boxes


def _split_wide_box(
    box: CharacterBox, median_height: float
) -> list[CharacterBox] | None:
    """Try to split touching characters at a narrow ink bridge.

    Looks at the vertical ink projection and cuts at the emptiest
    column in the middle band, but only when that column is a real
    valley. Joined capital letters (H-T-A written in one flow) touch
    through a crossbar about one brush thick - roughly 0.13 of the
    letter height - so a very wide box is allowed a valley up to
    0.20 of its height. The valley must also be shallow compared
    with the busiest column, so a single wide character like "W"
    or "M" (whose middle column carries half the height in ink)
    is not chopped in half on a guess.
    """
    projection = (box.ink > 0).sum(axis=0).astype(np.float32)
    width = box.width
    low = int(width * 0.25)
    high = int(width * 0.75)
    if high <= low:
        return None
    cut = low + int(np.argmin(projection[low:high]))
    valley = projection[cut]
    valley_limit = (
        0.20 * box.height
        if width > 1.5 * median_height
        else 0.14 * box.height
    )
    if valley > max(2.0, valley_limit):
        return None
    if valley > 0.30 * float(projection.max()):
        return None
    if min(cut, width - cut) < max(12.0, 0.20 * box.height):
        return None
    left_ink = box.ink[:, :cut].copy()
    right_ink = box.ink[:, cut:].copy()
    if (left_ink > 0).sum() < 30 or (right_ink > 0).sum() < 30:
        return None
    left_box = CharacterBox(
        ink=left_ink,
        left=box.left,
        right=box.left + cut - 1,
        top=box.top,
        bottom=box.bottom,
        area=int((left_ink > 0).sum()),
    )
    right_box = CharacterBox(
        ink=right_ink,
        left=box.left + cut,
        right=box.right,
        top=box.top,
        bottom=box.bottom,
        area=int((right_ink > 0).sum()),
    )
    return [left_box, right_box]


def segment_characters(
    ink: np.ndarray, max_characters: int = 40
) -> Segmentation:
    """Split writing ink into characters, left to right.

    Raises HybridInputError when nothing readable is present. A
    warning is returned (not an error) when a character still looks
    like two characters touching, so the page can ask for separated
    writing while still showing its best reading.
    """
    boxes = _components(ink)
    if not boxes:
        raise HybridInputError(
            "No writing could be found. Write bigger and clearer, "
            "with space between each character."
        )

    largest = max(box.area for box in boxes)
    # Drop specks: dust in a photo, stray clicks on the canvas. The
    # threshold stays low so the dot of an "i" or a decimal point in
    # a number survives.
    boxes = [box for box in boxes if box.area >= max(14, 0.012 * largest)]
    if not boxes:
        raise HybridInputError(
            "The writing is too small or too faint to read. Write "
            "bigger, with a thicker, darker pen."
        )

    boxes = _merge_stacked_parts(boxes)
    boxes.sort(key=lambda box: box.left)
    if len(boxes) >= 2:
        median_height = float(np.median([box.height for box in boxes]))
        boxes = _merge_close_fragments(boxes, median_height)
        boxes.sort(key=lambda box: box.left)

    warnings: list[str] = []
    if len(boxes) >= 2:
        median_height = float(np.median([box.height for box in boxes]))
        split_boxes: list[CharacterBox] = []
        for box in boxes:
            pieces = [box]
            # A box much wider than the writing is tall is probably
            # characters touching. Try valley splits, three rounds
            # at most, so three joined characters (H-T-A) can
            # separate. The valley test inside protects single wide
            # characters. (Splitting merely wider-than-neighbours
            # boxes was tried and rejected: a digit "2" next to a
            # narrow "1" has an equally shallow valley and was
            # chopped in two. The trigger sits above the widest
            # single characters - a capital T or W reaches about
            # 1.2x the writing height - while two joined letters
            # reach about 1.35x and three joined letters far more.)
            for _ in range(3):
                widened = []
                did_split = False
                for piece in pieces:
                    if piece.width > 1.28 * median_height and piece.width > 40:
                        halves = _split_wide_box(piece, median_height)
                        if halves:
                            widened.extend(halves)
                            did_split = True
                            continue
                    widened.append(piece)
                pieces = widened
                if not did_split:
                    break
            for piece in pieces:
                if piece.width > 1.7 * median_height and piece.width > 60:
                    warnings.append(
                        "Some characters look joined together. For a "
                        "correct reading, write each character "
                        "separated, with a small gap between them."
                    )
                    break
            split_boxes.extend(pieces)
        boxes = split_boxes

    boxes.sort(key=lambda box: box.left)
    if len(boxes) > max_characters:
        raise HybridInputError(
            f"That looks like more than {max_characters} characters. "
            "Write one number, name, or short line at a time."
        )
    # De-duplicate the joined warning.
    warnings = list(dict.fromkeys(warnings))
    return Segmentation(characters=boxes, warnings=warnings)


def word_gaps(characters: list[CharacterBox]) -> list[bool]:
    """For each character after the first: is there a word space before it?"""
    if len(characters) < 2:
        return []
    median_height = float(np.median([box.height for box in characters]))
    median_width = float(np.median([box.width for box in characters]))
    # A word space is roughly a letter wide; the gap between
    # letters of one word is much smaller. Ink margins inside each
    # character box make raw gaps look bigger than the pen gap, so
    # the threshold sits near a full character width.
    threshold = max(1.25 * median_width, 0.85 * median_height)
    gaps = []
    for previous, current in zip(characters, characters[1:]):
        gaps.append((current.left - previous.right - 1) > threshold)
    return gaps


def batch_frames(characters: list[CharacterBox]) -> np.ndarray:
    """Stack character frames into one model batch (n, 28, 28, 1)."""
    frames = np.stack([box.frame() for box in characters])
    return frames.reshape(-1, 28, 28, 1).astype(np.float32)
