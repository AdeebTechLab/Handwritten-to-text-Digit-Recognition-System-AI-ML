"""Signature pattern mode: enroll a personal writing pattern, then
check a new writing against it.

How it works, in plain words: the user writes their signature
pattern five times. Each sample is stored ONLY on this computer, in
data/signature/ (git-ignored, never part of any ZIP). Later, a new
writing is compared with the enrolled samples by shape similarity:
the normalised ink picture, its left-right and top-bottom ink
profiles, aspect ratio, and ink density. The best-matching enrolled
sample gives a similarity percentage.

This is pattern matching for a personal project. It is NOT identity
proof and NOT legal or security verification: a careful copy could
match, and a rushed genuine signature could miss. The page says so.

Privacy: signature samples stay in the local data folder. They are
never uploaded anywhere by this app. Do not commit data/signature/
to GitHub or share it; the Delete button removes the pattern.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from src.hybrid_common import HybridInputError, ink_from_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIGNATURE_DIR = PROJECT_ROOT / "data" / "signature"
ENROLLMENT_FILE = "pattern.json"
SAMPLES_NEEDED = 5

# Similarity at or above this is reported as a pattern match. The
# value was chosen from synthetic test patterns (genuine variations
# of one pattern versus clearly different patterns); see
# reports/hybrid_evaluation.json. It is a project threshold, not a
# security guarantee.
MATCH_THRESHOLD = 70.0

_TEMPLATE_WIDTH = 128
_TEMPLATE_HEIGHT = 64


@dataclass
class SignatureFeatures:
    template: np.ndarray  # blurred normalised ink, 64x128, 0..1
    profile_x: np.ndarray  # ink per column band
    profile_y: np.ndarray  # ink per row band
    aspect: float  # width / height of the writing
    density: float  # ink fraction inside the bounding box


@dataclass
class Enrollment:
    name: str
    created_at: str
    sample_files: list[str]


@dataclass
class VerifyResult:
    name: str
    similarity: float  # best enrolled-sample similarity, 0..100
    mean_similarity: float
    similarities: list[float]
    matched: bool
    threshold: float = MATCH_THRESHOLD


def crop_ink(ink: np.ndarray) -> np.ndarray:
    """Crop an ink array to its bounding box."""
    mask = ink > 0
    if not mask.any():
        raise HybridInputError(
            "No signature writing was found. Write your signature "
            "pattern big and clear, then try again."
        )
    rows = np.where(np.any(mask, axis=1))[0]
    cols = np.where(np.any(mask, axis=0))[0]
    return ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].astype(np.float32)


def ink_from_signature_input(image, source: str) -> np.ndarray:
    """Cropped ink for one signature sample (drawn, camera, upload)."""
    return crop_ink(ink_from_input(image, source))


def extract_features(cropped_ink: np.ndarray) -> SignatureFeatures:
    height, width = cropped_ink.shape
    aspect = width / max(1, height)
    density = float((cropped_ink > 0).mean())

    # Fit the writing into a fixed template, keeping its shape, so
    # samples written at different sizes can be compared.
    scale = min(_TEMPLATE_WIDTH / width, _TEMPLATE_HEIGHT / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = Image.fromarray(cropped_ink.astype(np.uint8)).resize(
        (new_width, new_height), Image.LANCZOS
    )
    template_image = Image.new("L", (_TEMPLATE_WIDTH, _TEMPLATE_HEIGHT), 0)
    template_image.paste(
        resized,
        ((_TEMPLATE_WIDTH - new_width) // 2, (_TEMPLATE_HEIGHT - new_height) // 2),
    )
    # A light blur makes the comparison forgive small stroke shifts,
    # the way a human eye forgives them.
    template_image = template_image.filter(ImageFilter.GaussianBlur(radius=1.6))
    template = np.asarray(template_image, dtype=np.float32) / 255.0

    profile_x = template.sum(axis=0)
    profile_x = profile_x.reshape(32, 4).sum(axis=1)
    profile_y = template.sum(axis=1)
    profile_y = profile_y.reshape(16, 4).sum(axis=1)
    return SignatureFeatures(
        template=template,
        profile_x=profile_x,
        profile_y=profile_y,
        aspect=float(aspect),
        density=density,
    )


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    first_flat = first.ravel().astype(np.float64)
    second_flat = second.ravel().astype(np.float64)
    denominator = np.linalg.norm(first_flat) * np.linalg.norm(second_flat)
    if denominator == 0:
        return 0.0
    return float(np.dot(first_flat, second_flat) / denominator)


def _shifted(template: np.ndarray, dy: int, dx: int) -> np.ndarray:
    shifted = np.zeros_like(template)
    height, width = template.shape
    src_y = slice(max(0, -dy), height - max(0, dy))
    dst_y = slice(max(0, dy), height - max(0, -dy))
    src_x = slice(max(0, -dx), width - max(0, dx))
    dst_x = slice(max(0, dx), width - max(0, -dx))
    shifted[dst_y, dst_x] = template[src_y, src_x]
    return shifted


def similarity(first: SignatureFeatures, second: SignatureFeatures) -> float:
    """Shape similarity between two signature samples, 0..100."""
    # Best template overlap allowing a few pixels of shift, because
    # nobody signs in exactly the same place twice.
    template_score = max(
        _cosine(first.template, _shifted(second.template, dy, dx))
        for dy in (-3, 0, 3)
        for dx in (-4, 0, 4)
    )
    profile_score = 0.5 * (
        _cosine(first.profile_x, second.profile_x)
        + _cosine(first.profile_y, second.profile_y)
    )
    aspect_score = 1.0 - min(
        1.0, abs(np.log(max(first.aspect, 1e-6) / max(second.aspect, 1e-6)))
    )
    density_score = 1.0 - min(1.0, abs(first.density - second.density) * 2.5)
    shape_score = 0.5 * (aspect_score + density_score)

    combined = 0.62 * template_score + 0.23 * profile_score + 0.15 * shape_score
    return float(max(0.0, min(100.0, combined * 100.0)))


# ---------------------------------------------------------------------------
# Local enrollment storage (this computer only)
# ---------------------------------------------------------------------------


def load_enrollment(directory: Path = SIGNATURE_DIR) -> Enrollment | None:
    path = Path(directory) / ENROLLMENT_FILE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Enrollment(
            name=str(data["name"]),
            created_at=str(data.get("created_at", "")),
            sample_files=list(data["samples"]),
        )
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def save_enrollment(
    name: str, ink_samples: list[np.ndarray], directory: Path = SIGNATURE_DIR
) -> Enrollment:
    """Save enrolled samples locally, replacing any previous pattern."""
    if len(ink_samples) < 3:
        raise HybridInputError(
            f"Write the signature pattern {SAMPLES_NEEDED} times "
            "before saving, so the pattern is learned properly."
        )
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)

    sample_files = []
    for index, sample in enumerate(ink_samples, start=1):
        ink = crop_ink(sample)
        filename = f"sample_{index}.png"
        # Store as a normal picture: dark ink on white paper.
        picture = Image.fromarray((255.0 - np.clip(ink, 0, 255)).astype(np.uint8))
        picture.save(directory / filename)
        sample_files.append(filename)

    enrollment = Enrollment(
        name=name.strip() or "My signature",
        created_at=datetime.now().isoformat(timespec="seconds"),
        sample_files=sample_files,
    )
    (directory / ENROLLMENT_FILE).write_text(
        json.dumps(
            {
                "name": enrollment.name,
                "created_at": enrollment.created_at,
                "samples": enrollment.sample_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return enrollment


def delete_enrollment(directory: Path = SIGNATURE_DIR) -> None:
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)


def _load_sample_features(
    enrollment: Enrollment, directory: Path = SIGNATURE_DIR
) -> list[SignatureFeatures]:
    features = []
    for filename in enrollment.sample_files:
        path = Path(directory) / filename
        if not path.exists():
            continue
        picture = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        ink = 255.0 - picture
        ink[ink < 48] = 0.0
        features.append(extract_features(crop_ink(ink)))
    return features


def verify_signature(
    cropped_ink: np.ndarray, directory: Path = SIGNATURE_DIR
) -> VerifyResult:
    """Compare a new signature writing with the enrolled pattern."""
    enrollment = load_enrollment(directory)
    if enrollment is None:
        raise HybridInputError(
            "No signature pattern is enrolled yet. Enroll your "
            f"pattern first by writing it {SAMPLES_NEEDED} times."
        )
    enrolled = _load_sample_features(enrollment, directory)
    if not enrolled:
        raise HybridInputError(
            "The enrolled signature samples could not be read. "
            "Delete the pattern and enroll it again."
        )
    candidate = extract_features(crop_ink(cropped_ink))
    similarities = [similarity(candidate, sample) for sample in enrolled]
    best = max(similarities)
    return VerifyResult(
        name=enrollment.name,
        similarity=best,
        mean_similarity=float(np.mean(similarities)),
        similarities=similarities,
        matched=best >= MATCH_THRESHOLD,
    )
