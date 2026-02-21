"""Main captcha recognition engine for TCI captchas.

This module provides the primary interface for solving TCI captchas.
It combines two recognition strategies:
1. CRNN model (primary): Fast, requires a trained model file
2. Template matching (fallback): Works without a trained model but needs
   a populated template library built by the user

Usage:
    solver = CaptchaSolver()

    # Solve from URL
    result = solver.solve_from_url("https://internet.tci.ir/panel/captcha/",
                                   proxy="socks5://127.0.0.1:1081")

    # Solve from bytes
    result = solver.solve(image_bytes)

    # Solve from file
    result = solver.solve("/path/to/captcha.jpg")

    print(result.digits)       # Persian: '۳۵۱۹'
    print(result.digits_ascii) # ASCII: '3519'
    print(result.confidence)   # 0.87
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .model import to_persian, from_persian_arabic, DEFAULT_MODEL_PATH
from .preprocess import preprocess, PreprocessResult


@dataclass
class SolveResult:
    """Result of solving a captcha."""
    digits: str          # Persian digits (e.g. '۳۵۱۹')
    digits_ascii: str    # ASCII digits (e.g. '3519')
    confidence: float    # 0.0 to 1.0
    method: str          # 'crnn', 'template', or 'failed'
    preprocess: Optional[PreprocessResult] = None


class CaptchaSolver:
    """TCI captcha solver.

    Automatically uses the CRNN model if available, falls back to
    template matching otherwise.

    Args:
        model_path: Path to trained CRNN model (.pt file).
                    Set to None to force template-only mode.
        template_dir: Path to template library directory.
        device: PyTorch device ('cpu', 'cuda', None=auto).
        min_confidence: Minimum confidence to trust CRNN result.
                        If below this, falls back to template matching.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        template_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
        min_confidence: float = 0.5,
    ):
        self.min_confidence = min_confidence
        self._model = None
        self._device = device
        self._templates = None

        # Try to load CRNN model
        if model_path is None:
            model_path = DEFAULT_MODEL_PATH
        self._model_path = Path(model_path)

        # Template dir
        if template_dir is None:
            template_dir = Path(__file__).parent.parent / "data" / "templates"
        self._template_dir = Path(template_dir)

    def _ensure_model_loaded(self) -> bool:
        """Load model if not already loaded. Returns True if model is available."""
        if self._model is not None:
            return True
        if not self._model_path.exists():
            return False
        try:
            from .model import load_model
            self._model = load_model(self._model_path, self._device)
            return True
        except Exception as e:
            print(f"Warning: Could not load CRNN model: {e}")
            return False

    def _ensure_templates_loaded(self) -> dict:
        """Load templates if not already loaded."""
        if self._templates is not None:
            return self._templates
        from .template import load_templates
        self._templates = load_templates(self._template_dir)
        return self._templates

    def solve(
        self,
        source: Union[bytes, str, "np.ndarray"],
        n_digits: Optional[int] = None,
    ) -> SolveResult:
        """Solve a captcha image.

        Args:
            source: Image as bytes, file path string, or numpy array.
            n_digits: Expected number of digits (5-7). Auto-detected if None.

        Returns:
            SolveResult with recognized digits and confidence.
        """
        # Preprocess
        result = preprocess(source)
        if n_digits is not None:
            result.estimated_digits = n_digits

        # Try CRNN model first
        if self._ensure_model_loaded():
            try:
                digits_ascii, confidence = self._solve_with_crnn(result)
                if confidence >= self.min_confidence and len(digits_ascii) >= 5:
                    return SolveResult(
                        digits=to_persian(digits_ascii),
                        digits_ascii=digits_ascii,
                        confidence=confidence,
                        method="crnn",
                        preprocess=result,
                    )
            except Exception as e:
                print(f"CRNN inference failed: {e}")

        # Fall back to template matching
        templates = self._ensure_templates_loaded()
        has_templates = any(t for t in templates.values())
        if has_templates:
            try:
                from .template import recognize_with_templates
                digits_ascii, confidence = self._solve_with_templates(
                    result, templates, n_digits
                )
                return SolveResult(
                    digits=to_persian(digits_ascii),
                    digits_ascii=digits_ascii,
                    confidence=confidence,
                    method="template",
                    preprocess=result,
                )
            except Exception as e:
                print(f"Template matching failed: {e}")

        return SolveResult(
            digits="",
            digits_ascii="",
            confidence=0.0,
            method="failed",
            preprocess=result,
        )

    def _solve_with_crnn(
        self, prep: PreprocessResult
    ) -> tuple[str, float]:
        """Run CRNN inference on the preprocessed image."""
        from .model import predict
        import torch
        device = "cpu"
        if self._device:
            device = self._device
        elif hasattr(self._model, "parameters"):
            device = next(self._model.parameters()).device.type
        return predict(self._model, prep.cleaned, device=device)

    def _solve_with_templates(
        self,
        prep: PreprocessResult,
        templates: dict,
        n_digits: Optional[int],
    ) -> tuple[str, float]:
        """Run template matching on the preprocessed image."""
        from .template import segment_digits, extract_digit_image, match_template

        n = n_digits or prep.estimated_digits
        segments = segment_digits(prep.cleaned, prep.col_profile, n)

        if not segments:
            return "", 0.0

        recognized = []
        confidences = []

        for (x_start, x_end) in segments:
            digit_img = extract_digit_image(prep.cleaned, x_start, x_end)
            digit_char, confidence = match_template(digit_img, templates)
            recognized.append(digit_char)
            confidences.append(confidence)

        text = "".join(recognized)
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return text, mean_conf

    def solve_from_url(
        self,
        url: str,
        proxy: Optional[str] = None,
        session=None,
        n_digits: Optional[int] = None,
        verify_ssl: Union[bool, str] = True,
    ) -> SolveResult:
        """Fetch and solve a captcha from a URL.

        Args:
            url: URL of the captcha image.
            proxy: Optional proxy URL (e.g. 'socks5://127.0.0.1:1081').
            session: Optional requests.Session to reuse.
            n_digits: Expected number of digits.
            verify_ssl: Passed directly to requests' ``verify`` parameter.
                        ``True`` (default) uses the system CA bundle.
                        Pass a path string for a custom CA bundle.
                        ``False`` disables verification — only use this when
                        the server has a self-signed cert on a fully trusted
                        internal network with no external access.

        Returns:
            SolveResult with recognized digits.
        """
        import requests
        from urllib.parse import urlparse

        # Restrict to safe URL schemes to prevent SSRF via file://, ftp://, etc.
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(
                f"Unsafe URL scheme '{parsed.scheme}'; only http and https are allowed."
            )

        proxies = None
        if proxy:
            proxies = {"http": proxy, "https": proxy}

        if session is None:
            session = requests.Session()

        resp = session.get(url, proxies=proxies, verify=verify_ssl, timeout=15)
        resp.raise_for_status()

        return self.solve(resp.content, n_digits=n_digits)

    def add_template(
        self,
        digit_char: str,
        source: Union[bytes, str, "np.ndarray"],
        n_digits: Optional[int] = None,
        digit_index: int = 0,
    ) -> Path:
        """Manually add a digit template from a captcha image.

        Useful for building the template library when the solver is uncertain.

        Args:
            digit_char: The correct ASCII digit ('0'-'9').
            source: The captcha image containing the digit.
            n_digits: Total digits in the captcha.
            digit_index: Which digit position (0-based) to extract as template.

        Returns:
            Path where the template was saved.
        """
        from .template import (
            segment_digits, extract_digit_image, save_template
        )

        prep = preprocess(source)
        n = n_digits or prep.estimated_digits
        segments = segment_digits(prep.cleaned, prep.col_profile, n)

        if not segments or digit_index >= len(segments):
            raise ValueError(
                f"Could not extract digit at position {digit_index}. "
                f"Found {len(segments)} segments."
            )

        x_start, x_end = segments[digit_index]
        digit_img = extract_digit_image(prep.cleaned, x_start, x_end)

        return save_template(digit_char, digit_img, self._template_dir)
