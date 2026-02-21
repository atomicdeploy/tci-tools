"""Template-based digit recognition for TCI captchas.

This module implements a fallback recognition strategy using template matching.
When the CRNN model is unavailable or has low confidence, this module can be
used to match digit images against a library of labeled templates.

Template library structure (data/templates/):
  data/
    templates/
      0/   <- ASCII digit '0' (Persian digit ۰)
        template_001.png
        template_002.png
        ...
      1/
        ...
      ...
      9/
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .preprocess import (
    preprocess,
    get_text_region,
    CAPTCHA_WIDTH,
    CAPTCHA_HEIGHT,
)

TEMPLATE_DIR = Path(__file__).parent.parent / "data" / "templates"
DIGIT_CHARS = "0123456789"

# Segmentation parameters
MIN_DIGIT_WIDTH = 15   # pixels
MAX_DIGIT_WIDTH = 80   # pixels
SIMILARITY_THRESHOLD = 0.60  # min similarity for a template match


def load_templates(template_dir: str | Path = TEMPLATE_DIR) -> dict[str, list[np.ndarray]]:
    """Load all digit templates from the template directory.

    Returns:
        Dict mapping ASCII digit char ('0'-'9') to list of template arrays.
        Templates are binary images (text=255, background=0) of individual digits.
    """
    template_dir = Path(template_dir)
    templates: dict[str, list[np.ndarray]] = {d: [] for d in DIGIT_CHARS}

    if not template_dir.exists():
        return templates

    for digit_char in DIGIT_CHARS:
        digit_dir = template_dir / digit_char
        if not digit_dir.exists():
            continue
        for img_file in sorted(list(digit_dir.glob("*.png")) + list(digit_dir.glob("*.jpg"))):
            try:
                img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    _, binary = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)
                    templates[digit_char].append(binary)
            except Exception:
                continue

    return templates


def save_template(digit_char: str, digit_img: np.ndarray,
                  template_dir: str | Path = TEMPLATE_DIR) -> Path:
    """Save a new digit template to the template library.

    Args:
        digit_char: ASCII digit character ('0'-'9').
        digit_img: Binary image of the digit (text=255, background=0).
        template_dir: Root template directory.

    Returns:
        Path where the template was saved.
    """
    template_dir = Path(template_dir)
    digit_dir = template_dir / digit_char
    digit_dir.mkdir(parents=True, exist_ok=True)

    # Find next available filename
    existing = list(digit_dir.glob("template_*.png"))
    n = len(existing) + 1
    save_path = digit_dir / f"template_{n:03d}.png"

    cv2.imwrite(str(save_path), digit_img)
    return save_path


def segment_digits(
    cleaned: np.ndarray,
    col_profile: np.ndarray,
    n_digits: int,
) -> list[tuple[int, int]]:
    """Find digit column boundaries using projection profile analysis.

    The algorithm:
    1. Smooth the column profile with a Gaussian kernel
    2. Find local minima (valleys) as potential character boundaries
    3. Select the best n_digits-1 valleys to create n_digits segments

    Args:
        cleaned: Noise-removed binary image (text=255)
        col_profile: Column projection (sum of dark pixels per column)
        n_digits: Expected number of digits

    Returns:
        List of (x_start, x_end) tuples for each digit segment.
        May return fewer than n_digits if not enough valleys found.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    # Find text region boundaries
    nonzero = np.where(col_profile >= 3)[0]
    if len(nonzero) == 0:
        return []
    x_start = int(nonzero[0])
    x_end = int(nonzero[-1])

    # Smooth the profile
    profile_region = col_profile[x_start:x_end + 1].astype(float)
    smoothed = gaussian_filter1d(profile_region, sigma=2.0)

    # Find local minima (valleys between digits)
    # Invert to find valleys as peaks
    inverted = smoothed.max() - smoothed
    peaks, props = find_peaks(inverted, distance=MIN_DIGIT_WIDTH)

    # Filter to only include significant valleys
    if len(peaks) == 0:
        # No valleys: divide equally
        width = x_end - x_start + 1
        seg_width = width // n_digits
        return [
            (x_start + i * seg_width, x_start + (i + 1) * seg_width - 1)
            for i in range(n_digits)
        ]

    # Select best n_digits-1 valleys (deepest ones)
    valley_depths = smoothed[peaks]
    # Sort valleys by depth (ascending = deeper valleys first)
    sorted_peaks = peaks[np.argsort(valley_depths)]
    selected_valleys = sorted(sorted_peaks[:n_digits - 1])

    # Convert back to absolute coordinates
    split_points = [x_start] + [x_start + v for v in selected_valleys] + [x_end + 1]

    # Build segments
    segments = []
    for i in range(len(split_points) - 1):
        seg_start = split_points[i]
        seg_end = split_points[i + 1] - 1
        if seg_end >= seg_start and seg_end - seg_start >= MIN_DIGIT_WIDTH:
            segments.append((seg_start, seg_end))

    return segments


def extract_digit_image(
    cleaned: np.ndarray,
    x_start: int,
    x_end: int,
    target_h: int = 48,
    target_w: int = 32,
) -> np.ndarray:
    """Extract and normalize a single digit image from the cleaned captcha.

    Args:
        cleaned: Full cleaned binary image.
        x_start: Left column of the digit region.
        x_end: Right column (inclusive) of the digit region.
        target_h: Resize height.
        target_w: Resize width.

    Returns:
        Binary image of shape (target_h, target_w), text=255.
    """
    # Crop column
    crop = cleaned[:, x_start:x_end + 1]

    # Tight row crop
    row_profile = np.sum(crop, axis=1)
    nonzero_rows = np.where(row_profile > 0)[0]
    if len(nonzero_rows) > 0:
        crop = crop[nonzero_rows[0]:nonzero_rows[-1] + 1, :]

    # Resize to standard size
    if crop.size == 0:
        return np.zeros((target_h, target_w), dtype=np.uint8)

    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(resized, 64, 255, cv2.THRESH_BINARY)
    return binary


def match_template(
    digit_img: np.ndarray,
    templates: dict[str, list[np.ndarray]],
) -> tuple[str, float]:
    """Find the best matching digit template.

    Uses normalized cross-correlation (NCC) as the similarity metric.
    Both the query and templates are resized to the same dimensions.

    Args:
        digit_img: Binary image of the digit to classify.
        templates: Dict of digit templates from load_templates().

    Returns:
        (best_digit_char, similarity) where similarity is in [0, 1].
        Returns ('?', 0.0) if no templates are available.
    """
    if not any(t for t in templates.values()):
        return "?", 0.0

    target_h, target_w = digit_img.shape[:2]
    best_digit = "?"
    best_score = -1.0

    # Normalize query image
    query = digit_img.astype(np.float32) / 255.0

    for digit_char, tmpl_list in templates.items():
        for tmpl in tmpl_list:
            # Resize template to match query
            tmpl_resized = cv2.resize(tmpl, (target_w, target_h),
                                      interpolation=cv2.INTER_AREA)
            tmpl_norm = tmpl_resized.astype(np.float32) / 255.0

            # Structural similarity (faster than full SSIM)
            score = float(np.corrcoef(query.flatten(), tmpl_norm.flatten())[0, 1])
            if np.isnan(score):
                score = 0.0

            if score > best_score:
                best_score = score
                best_digit = digit_char

    return best_digit, (best_score + 1.0) / 2.0  # normalize to [0, 1]


def recognize_with_templates(
    source: bytes | str | np.ndarray,
    template_dir: str | Path = TEMPLATE_DIR,
    n_digits: Optional[int] = None,
) -> tuple[str, float]:
    """Recognize digits using template matching.

    Args:
        source: Image source (bytes, file path, or numpy array).
        template_dir: Path to template directory.
        n_digits: Expected digit count (5-7). If None, estimated automatically.

    Returns:
        (digit_string, confidence) using ASCII '0'-'9'.
        Low confidence (<SIMILARITY_THRESHOLD) indicates uncertain results.
    """
    templates = load_templates(template_dir)
    has_templates = any(t for t in templates.values())

    result = preprocess(source)
    if n_digits is None:
        n_digits = result.estimated_digits

    segments = segment_digits(result.cleaned, result.col_profile, n_digits)

    if not segments:
        return "", 0.0

    if not has_templates:
        # No templates available: return empty with segments count
        return "?" * len(segments), 0.0

    recognized = []
    confidences = []

    for (x_start, x_end) in segments:
        digit_img = extract_digit_image(result.cleaned, x_start, x_end)
        digit_char, confidence = match_template(digit_img, templates)
        recognized.append(digit_char)
        confidences.append(confidence)

    text = "".join(recognized)
    mean_conf = float(np.mean(confidences)) if confidences else 0.0
    return text, mean_conf
