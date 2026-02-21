"""Image preprocessing pipeline for TCI captchas.

The captcha characteristics:
- 306x64 pixels, JPEG format
- Dark blue text on white background
- Persian/Arabic digits (5-7)
- Noise: ~1px diagonal lines and ~2px dots
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image


@dataclass
class PreprocessResult:
    """Result of preprocessing a captcha image."""
    binary: np.ndarray          # Binary image (255=text, 0=background)
    cleaned: np.ndarray         # Noise-removed binary image
    text_bbox: tuple[int, int, int, int]  # (x, y, w, h) bounding box of text
    col_profile: np.ndarray     # Column projection profile of cleaned image
    row_profile: np.ndarray     # Row projection profile of cleaned image
    estimated_digits: int       # Estimated number of digits


CAPTCHA_WIDTH = 306
CAPTCHA_HEIGHT = 64

# Noise thresholds (tuned for TCI captchas)
DOT_AREA_MAX = 20        # Max pixel area for a noise dot (~2px dot)
LINE_ASPECT_MIN = 8.0    # Min aspect ratio for a noise line (long thin line)
LINE_AREA_MAX = 200      # Max pixel area for a noise line
DIGIT_AREA_MIN = 100     # Min pixel area to be considered a digit component


def load_image(source: bytes | str | np.ndarray) -> np.ndarray:
    """Load image from bytes, file path, or numpy array. Returns RGB array."""
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
        if source.shape[2] == 4:
            return cv2.cvtColor(source, cv2.COLOR_RGBA2RGB)
        return source
    if isinstance(source, bytes):
        arr = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # file path
    img = cv2.imread(str(source))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_binary(rgb: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Convert RGB captcha image to binary (text=255, background=0).

    Uses Otsu's thresholding if threshold is None, otherwise fixed threshold.
    The captcha has dark blue text (~gray value 35-60) on white (~250-255).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if threshold is None:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    return binary


def remove_noise(binary: np.ndarray) -> np.ndarray:
    """Remove noise pixels (dots and thin lines) from the binary image.

    The TCI captcha has two types of noise:
    1. Small dots (~2px, area<=20)
    2. Thin lines (~1px wide, high aspect ratio)

    Uses connected component analysis to identify and remove noise.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    cleaned = np.zeros_like(binary)
    for j in range(1, num_labels):
        area = int(stats[j, cv2.CC_STAT_AREA])
        w = int(stats[j, cv2.CC_STAT_WIDTH])
        h = int(stats[j, cv2.CC_STAT_HEIGHT])

        # Skip noise dots (very small)
        if area <= DOT_AREA_MAX:
            continue

        # Skip thin horizontal/vertical lines
        if area <= LINE_AREA_MAX:
            aspect = max(w, h) / max(min(w, h), 1)
            if aspect >= LINE_ASPECT_MIN:
                continue

        cleaned[labels == j] = 255

    return cleaned


def find_text_bbox(cleaned: np.ndarray, min_col_sum: int = 8) -> tuple[int, int, int, int]:
    """Find the tight bounding box around text content.

    Returns (x, y, w, h) where x,y is top-left corner.
    """
    col_profile = np.sum(cleaned, axis=0) // 255
    row_profile = np.sum(cleaned, axis=1) // 255

    cols = np.where(col_profile >= min_col_sum)[0]
    rows = np.where(row_profile >= 5)[0]

    if len(cols) == 0 or len(rows) == 0:
        return (0, 0, CAPTCHA_WIDTH, CAPTCHA_HEIGHT)

    x = int(cols[0])
    x_end = int(cols[-1])
    y = int(rows[0])
    y_end = int(rows[-1])

    return (x, y, x_end - x + 1, y_end - y + 1)


def estimate_digit_count(col_profile: np.ndarray, text_bbox: tuple) -> int:
    """Estimate the number of digits based on text width and profile peaks.

    The captcha has 5-7 Persian/Arabic digits. We use the text width and
    the number of peaks in the column profile to estimate the count.
    """
    tx, ty, tw, th = text_bbox

    # Average digit width in the real captchas is roughly 25-45 pixels
    # Use the text width to estimate digit count
    avg_digit_width_estimate = 35  # pixels, empirical
    count_from_width = max(5, min(7, round(tw / avg_digit_width_estimate)))

    return count_from_width


def preprocess(source: bytes | str | np.ndarray) -> PreprocessResult:
    """Full preprocessing pipeline for a TCI captcha image.

    Steps:
    1. Load and convert to binary
    2. Remove noise (dots and thin lines)
    3. Find text bounding box
    4. Compute projection profiles
    5. Estimate digit count

    Returns PreprocessResult with all intermediate results.
    """
    rgb = load_image(source)
    binary = to_binary(rgb)
    cleaned = remove_noise(binary)

    text_bbox = find_text_bbox(cleaned)

    col_profile = np.sum(cleaned, axis=0) // 255
    row_profile = np.sum(cleaned, axis=1) // 255

    estimated_digits = estimate_digit_count(col_profile, text_bbox)

    return PreprocessResult(
        binary=binary,
        cleaned=cleaned,
        text_bbox=text_bbox,
        col_profile=col_profile,
        row_profile=row_profile,
        estimated_digits=estimated_digits,
    )


def get_text_region(cleaned: np.ndarray, text_bbox: tuple) -> np.ndarray:
    """Crop the cleaned image to just the text region."""
    x, y, w, h = text_bbox
    return cleaned[y:y + h, x:x + w]
