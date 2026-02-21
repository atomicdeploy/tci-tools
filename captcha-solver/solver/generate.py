"""Synthetic captcha generator for training data.

Generates captcha images that mimic the TCI captcha structure:
- 306x64 pixels
- Persian digits (۰-۹), 5-7 digits per captcha
- Multiple fonts
- Random noise: diagonal lines (~1px wide), dots (~2px)
"""

from __future__ import annotations

import io
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAPTCHA_WIDTH = 306
CAPTCHA_HEIGHT = 64
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"

# Available fonts for captcha generation
# These fonts are bundled in the repository under data/fonts/
FONT_DIR = Path(__file__).parent.parent / "data" / "fonts"
SYSTEM_FONT_PATHS = [
    "/usr/share/fonts/truetype/farsiweb/nazli.ttf",
    "/usr/share/fonts/truetype/farsiweb/titr.ttf",
    "/usr/share/fonts/truetype/farsiweb/homa.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoKufiArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
]

# Morvarid font — bundled in data/fonts/
MORVARID_FONT_PATH = FONT_DIR / "bmorvarid.ttf"

# Known fixed font sizes (measured from real TCI captcha images).
# When one of these fonts is selected, the specified pt size is used directly
# instead of auto-sizing.  All digits in each image therefore appear at the
# same size and position, matching the real captcha server behaviour.
KNOWN_FONT_SIZES: dict[str, int] = {
    "bmorvarid.ttf": 64,
}

# Background color range (white-ish)
BG_COLOR_RANGE = (245, 255)
# Text color: dark blue range
TEXT_COLOR = (0, 0, 100)
TEXT_COLOR_RANGE = (0, 40)   # variation in each channel


def get_available_fonts() -> list[str]:
    """Return list of available Persian font paths."""
    available = []
    # Check data/fonts/ directory first
    if FONT_DIR.exists():
        available.extend(str(f) for f in FONT_DIR.glob("*.ttf"))
        available.extend(str(f) for f in FONT_DIR.glob("*.otf"))
    # Fall back to system fonts
    for path in SYSTEM_FONT_PATHS:
        if Path(path).exists():
            available.append(path)
    return available


def random_text_color() -> tuple[int, int, int]:
    """Generate a random dark-blue-ish color for the text."""
    r = random.randint(0, TEXT_COLOR_RANGE[1])
    g = random.randint(0, TEXT_COLOR_RANGE[1])
    b = random.randint(50, 120)
    return (r, g, b)


def random_bg_color() -> tuple[int, int, int]:
    """Generate a random near-white background color."""
    v = random.randint(*BG_COLOR_RANGE)
    return (v, v, v)


def add_noise_dots(draw: ImageDraw.Draw, n_dots: int = 15,
                   width: int = CAPTCHA_WIDTH,
                   height: int = CAPTCHA_HEIGHT,
                   color: tuple = (0, 0, 100)) -> None:
    """Add ~2px noise dots scattered across the image."""
    for _ in range(n_dots):
        x = random.randint(2, width - 3)
        y = random.randint(2, height - 3)
        # 3x3 cross shape (area ~5)
        draw.point((x, y), fill=color)
        draw.point((x + 1, y), fill=color)
        draw.point((x, y + 1), fill=color)
        draw.point((x - 1, y), fill=color)
        draw.point((x, y - 1), fill=color)


def add_noise_lines(draw: ImageDraw.Draw,
                    n_lines: int = 3,
                    width: int = CAPTCHA_WIDTH,
                    height: int = CAPTCHA_HEIGHT,
                    color: tuple = (0, 0, 100)) -> None:
    """Add ~1px wide diagonal or straight noise lines."""
    for _ in range(n_lines):
        line_type = random.choice(["diagonal", "horizontal", "vertical"])
        if line_type == "diagonal":
            # Diagonal line from edge to edge, 1px wide
            start_x = random.randint(0, width)
            start_y = random.choice([0, height - 1])
            end_x = random.randint(0, width)
            end_y = height - 1 - start_y
            draw.line([(start_x, start_y), (end_x, end_y)], fill=color, width=1)
        elif line_type == "horizontal":
            y = random.randint(0, height - 1)
            x_start = random.randint(0, width // 3)
            x_end = random.randint(width * 2 // 3, width - 1)
            draw.line([(x_start, y), (x_end, y)], fill=color, width=1)
        else:  # vertical
            x = random.randint(0, width - 1)
            y_start = random.randint(0, height // 3)
            y_end = random.randint(height * 2 // 3, height - 1)
            draw.line([(x, y_start), (x, y_end)], fill=color, width=1)


def generate_captcha(
    digits: Optional[str] = None,
    font_path: Optional[str] = None,
    font_size: Optional[int] = None,
    add_noise: bool = True,
    n_dots: int = 15,
    n_lines: int = 3,
) -> tuple[Image.Image, str]:
    """Generate a single synthetic captcha image.

    Args:
        digits: Digit string to render. If None, generates 5-7 random digits.
        font_path: Path to font file. If None, picks a random available font.
        font_size: Font size in pixels.  If None, uses the known fixed size
            for the chosen font (from ``KNOWN_FONT_SIZES``), or falls back to
            auto-sizing so that the text fills ~85% of the image width.
            Passing an explicit value always overrides both defaults.
        add_noise: Whether to add noise dots and lines.
        n_dots: Number of noise dots.
        n_lines: Number of noise lines.

    Returns:
        (PIL Image, digit string in ASCII '0'-'9')
    """
    available_fonts = get_available_fonts()
    if not available_fonts:
        raise RuntimeError(
            "No Persian fonts found. Please install fonts-farsiweb or "
            "add fonts to data/fonts/"
        )

    if digits is None:
        n_digits = random.randint(5, 7)
        digits = "".join(random.choice("0123456789") for _ in range(n_digits))

    if font_path is None:
        font_path = random.choice(available_fonts)

    # Persian digit string to render
    persian_text = "".join(PERSIAN_DIGITS[int(d)] for d in digits)

    # Resolve font size: explicit arg > known fixed size > auto-size
    if font_size is None:
        font_basename = Path(font_path).name
        if font_basename in KNOWN_FONT_SIZES:
            # Use the fixed size measured from real captcha images so that all
            # digits render at the same size and position regardless of how
            # many digits are in the string.
            font_size = KNOWN_FONT_SIZES[font_basename]
        else:
            # Auto-size: binary-search for the largest size where the text
            # still fits within ~85% of the image width.
            target_width = int(CAPTCHA_WIDTH * 0.85)
            lo, hi = 20, 80
            while lo < hi - 1:
                mid = (lo + hi) // 2
                try:
                    font = ImageFont.truetype(font_path, mid)
                except Exception:
                    font = ImageFont.load_default()
                img_tmp = Image.new("RGB", (CAPTCHA_WIDTH, CAPTCHA_HEIGHT))
                draw_tmp = ImageDraw.Draw(img_tmp)
                bbox = draw_tmp.textbbox((0, 0), persian_text, font=font)
                tw = bbox[2] - bbox[0]
                if tw < target_width:
                    lo = mid
                else:
                    hi = mid
            font_size = lo

    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()

    # Create image
    bg_color = random_bg_color()
    text_color = random_text_color()
    img = Image.new("RGB", (CAPTCHA_WIDTH, CAPTCHA_HEIGHT), bg_color)
    draw = ImageDraw.Draw(img)

    # Get text bounding box
    bbox = draw.textbbox((0, 0), persian_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # Center the text horizontally and vertically
    x = (CAPTCHA_WIDTH - text_w) // 2 - bbox[0]
    y = (CAPTCHA_HEIGHT - text_h) // 2 - bbox[1]

    # Draw text
    draw.text((x, y), persian_text, font=font, fill=text_color)

    # Add noise
    if add_noise:
        noise_color = (
            random.randint(0, 30),
            random.randint(0, 30),
            random.randint(60, 130),
        )
        add_noise_dots(draw, n_dots=n_dots, color=noise_color)
        add_noise_lines(draw, n_lines=n_lines, color=noise_color)

    return img, digits


def generate_dataset(
    output_dir: str | Path,
    n_samples: int = 10000,
    seed: int = 42,
    formats: tuple = ("jpg",),
    font_path: Optional[str | Path] = None,
) -> Path:
    """Generate a dataset of synthetic captcha images for training.

    Args:
        output_dir: Directory to save images and labels.
        n_samples: Number of samples to generate.
        seed: Random seed for reproducibility.
        formats: Image formats to save ('jpg', 'png').
        font_path: Font file to use for every image.  If None, a random font
            is selected for each image.  Pass ``str(MORVARID_FONT_PATH)`` (or
            any entry from ``KNOWN_FONT_SIZES``) to produce a single-font
            dataset with a fixed point size.

    Returns:
        Path to the labels CSV file.
    """
    import csv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)

    font_path_str = str(font_path) if font_path is not None else None

    labels_path = output_dir / "labels.csv"
    with open(labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])

        for i in range(n_samples):
            img, label = generate_captcha(font_path=font_path_str)
            fmt = random.choice(formats)
            filename = f"{i:06d}.{fmt}"
            save_path = images_dir / filename

            if fmt == "jpg":
                img.save(str(save_path), "JPEG", quality=85)
            else:
                img.save(str(save_path))

            writer.writerow([filename, label])

            if (i + 1) % 1000 == 0:
                print(f"Generated {i + 1}/{n_samples} samples")

    print(f"Dataset saved to {output_dir}")
    return labels_path
