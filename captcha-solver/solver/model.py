"""CRNN (Convolutional Recurrent Neural Network) model for captcha recognition.

Architecture:
- CNN backbone: Extract visual features from the captcha image
- BiLSTM: Model sequence context
- CTC loss: Train without explicit character segmentation
- CTC decoder: Decode output to digit sequence

The model accepts a fixed-height binary image and outputs a sequence of
Persian/Arabic digits (0-9 as Unicode ۰-۹).

Unicode:
  Persian digits: ۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹ (U+06F0 to U+06F9)
  Arabic digits:  ٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩ (U+0660 to U+0669)
  We normalize Arabic to Persian digits in output.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Character set: blank (CTC) + digits 0-9
# We map both Persian and Arabic digits to the same index 0-9
BLANK_INDEX = 0
DIGIT_CHARS = "0123456789"   # internal representation (ASCII)
NUM_CLASSES = len(DIGIT_CHARS) + 1  # +1 for CTC blank

# Input dimensions
IMG_HEIGHT = 64
IMG_WIDTH = 306

# Normalization: resize width to fixed value for consistent feature extraction
NORMALIZED_WIDTH = 256
NORMALIZED_HEIGHT = 32


def normalize_captcha(binary: np.ndarray) -> np.ndarray:
    """Normalize binary captcha image to (NORMALIZED_HEIGHT, NORMALIZED_WIDTH).

    The binary image is text=255, background=0. We flip it so
    text=0 (dark), background=1 (light) for the CNN input,
    then normalize to [0, 1].

    Returns float32 array of shape (NORMALIZED_HEIGHT, NORMALIZED_WIDTH).
    """
    import cv2
    # Invert: text becomes 0 (dark), background becomes 1 (white)
    normalized = cv2.resize(
        binary,
        (NORMALIZED_WIDTH, NORMALIZED_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    # Normalize to [0, 1] where 1=text, 0=background
    return normalized.astype(np.float32) / 255.0


class ConvBnRelu(nn.Module):
    """Conv2D + BatchNorm + ReLU block."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class CRNN(nn.Module):
    """Convolutional Recurrent Neural Network for captcha recognition.

    Input:  (batch, 1, NORMALIZED_HEIGHT, NORMALIZED_WIDTH)
    Output: (sequence_length, batch, NUM_CLASSES)
    """

    def __init__(self, num_classes: int = NUM_CLASSES, lstm_hidden: int = 128):
        super().__init__()

        # CNN feature extractor
        # Input: (B, 1, 32, 256) -> (B, 512, 1, 64)
        self.cnn = nn.Sequential(
            ConvBnRelu(1, 32, 3, padding=1),       # (B, 32, 32, 256)
            nn.MaxPool2d(2, 2),                     # (B, 32, 16, 128)

            ConvBnRelu(32, 64, 3, padding=1),       # (B, 64, 16, 128)
            nn.MaxPool2d(2, 2),                     # (B, 64, 8, 64)

            ConvBnRelu(64, 128, 3, padding=1),      # (B, 128, 8, 64)
            ConvBnRelu(128, 128, 3, padding=1),     # (B, 128, 8, 64)
            nn.MaxPool2d((2, 1), (2, 1)),           # (B, 128, 4, 64)

            ConvBnRelu(128, 256, 3, padding=1),     # (B, 256, 4, 64)
            ConvBnRelu(256, 256, 3, padding=1),     # (B, 256, 4, 64)
            nn.MaxPool2d((2, 1), (2, 1)),           # (B, 256, 2, 64)

            ConvBnRelu(256, 512, 3, padding=1),     # (B, 512, 2, 64)
            ConvBnRelu(512, 512, 3, padding=1),     # (B, 512, 2, 64)
            nn.MaxPool2d((2, 1), (2, 1)),           # (B, 512, 1, 64)
        )

        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=False,
            bidirectional=True,
            dropout=0.2,
        )

        # Output projection
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, height, width) float tensor in [0, 1]
        Returns:
            (seq_len, batch, num_classes) log probabilities
        """
        # CNN features: (batch, 512, 1, 64)
        features = self.cnn(x)

        # Squeeze height dimension: (batch, 512, 64)
        b, c, h, w = features.shape
        assert h == 1, f"Expected height 1, got {h}"
        features = features.squeeze(2)  # (batch, 512, 64)

        # Permute to sequence-first: (64, batch, 512)
        features = features.permute(2, 0, 1)

        # LSTM: (64, batch, 256)
        lstm_out, _ = self.lstm(features)

        # FC: (64, batch, num_classes)
        output = self.fc(lstm_out)

        # Log softmax for CTC loss
        return F.log_softmax(output, dim=2)


def ctc_decode(log_probs: torch.Tensor, blank: int = BLANK_INDEX) -> list[str]:
    """Decode CTC output using greedy best-path decoding.

    Args:
        log_probs: (seq_len, batch, num_classes) tensor
        blank: blank token index

    Returns:
        List of decoded strings (one per batch item)
    """
    # Best path: argmax at each timestep
    best_path = torch.argmax(log_probs, dim=2)  # (seq_len, batch)
    best_path = best_path.permute(1, 0)  # (batch, seq_len)

    results = []
    for sequence in best_path.cpu().numpy():
        # Remove consecutive duplicates and blanks
        decoded = []
        prev = blank
        for idx in sequence:
            if idx != blank and idx != prev:
                decoded.append(DIGIT_CHARS[idx - 1] if idx > 0 else "")
            prev = idx
        # Filter empty
        text = "".join(c for c in decoded if c)
        results.append(text)

    return results


def to_persian(text: str) -> str:
    """Convert ASCII digits to Persian Unicode digits."""
    table = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
    return text.translate(table)


def from_persian_arabic(text: str) -> str:
    """Normalize Persian/Arabic digit strings to ASCII digits."""
    result = []
    for ch in text:
        code = ord(ch)
        if 0x06F0 <= code <= 0x06F9:  # Persian ۰-۹
            result.append(str(code - 0x06F0))
        elif 0x0660 <= code <= 0x0669:  # Arabic ٠-٩
            result.append(str(code - 0x0660))
        elif ch.isdigit():
            result.append(ch)
    return "".join(result)


DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "data" / "model.pt"


def load_model(model_path: Optional[str | Path] = None,
               device: Optional[str] = None) -> CRNN:
    """Load a trained CRNN model from disk.

    Args:
        model_path: Path to the model checkpoint. Defaults to data/model.pt
        device: 'cpu', 'cuda', or None (auto-detect)

    Returns:
        Loaded CRNN model in eval mode.
    """
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CRNN()
    state = torch.load(str(model_path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict(model: CRNN, binary: np.ndarray,
            device: str = "cpu") -> tuple[str, float]:
    """Run inference on a preprocessed binary captcha image.

    Args:
        model: Trained CRNN model
        binary: Binary image (text=255, background=0), shape (H, W)
        device: torch device string

    Returns:
        (digits_string, confidence) where digits_string uses ASCII '0'-'9'
        and confidence is in [0, 1].
    """
    normalized = normalize_captcha(binary)  # (32, 256) float32

    # Add batch and channel dims: (1, 1, 32, 256)
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        log_probs = model(tensor)  # (64, 1, NUM_CLASSES)

    decoded = ctc_decode(log_probs)
    result_text = decoded[0] if decoded else ""

    # Compute confidence: mean of max probability at each timestep
    probs = torch.exp(log_probs[:, 0, :])  # (seq_len, num_classes)
    max_probs = probs.max(dim=1).values   # (seq_len,)
    confidence = float(max_probs.mean().item())

    return result_text, confidence
