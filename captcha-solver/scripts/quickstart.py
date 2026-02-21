#!/usr/bin/env python3
"""Quick-start script: generate training data, train the model, and test it.

Usage:
    python scripts/quickstart.py

This will:
1. Generate 5000 synthetic captcha images
2. Train the CRNN model for 30 epochs
3. Test on real captchas (if SOCKS proxy is available)
"""

import sys
import os
from pathlib import Path

# Add parent dir to path
sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_DIR = Path(__file__).parent.parent / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MODEL_PATH = DATA_DIR / "model.pt"
N_SYNTHETIC = 5000
EPOCHS = 30


def main():
    print("=" * 60)
    print("TCI Captcha Solver - Quick Start")
    print("=" * 60)

    # Step 1: Generate synthetic training data
    print(f"\n[1/3] Generating {N_SYNTHETIC} synthetic captcha images...")
    from solver.generate import generate_dataset, get_available_fonts

    fonts = get_available_fonts()
    print(f"  Found {len(fonts)} Persian/Arabic fonts")
    if not fonts:
        print("  ERROR: No fonts found! Please install fonts-farsiweb:")
        print("         sudo apt-get install fonts-farsiweb")
        sys.exit(1)

    labels_path = generate_dataset(SYNTHETIC_DIR, n_samples=N_SYNTHETIC)
    print(f"  Saved to: {SYNTHETIC_DIR}")
    print(f"  Labels: {labels_path}")

    # Step 2: Train model
    print(f"\n[2/3] Training CRNN model ({EPOCHS} epochs)...")
    from solver.train import train

    train(
        data_dir=SYNTHETIC_DIR,
        output_path=MODEL_PATH,
        epochs=EPOCHS,
        batch_size=64,
    )

    # Step 3: Test on real captchas
    print("\n[3/3] Testing on real captchas...")
    test_real_captchas()


def test_real_captchas():
    """Try to fetch and solve real captchas using the trained model."""
    CAPTCHA_URL = "https://internet.tci.ir/panel/captcha/"
    PROXY = "socks5://127.0.0.1:1081"

    try:
        import requests
    except ImportError:
        print("  requests not installed, skipping live test")
        return

    from solver.recognize import CaptchaSolver

    solver = CaptchaSolver(model_path=MODEL_PATH)

    print(f"  Fetching captchas from {CAPTCHA_URL}")
    print(f"  Using proxy: {PROXY}")
    print()

    n_tested = 0
    for i in range(5):
        try:
            import time
            time.sleep(0.6)  # Rate limiting
            result = solver.solve_from_url(CAPTCHA_URL, proxy=PROXY)
            n_tested += 1
            persian = result.digits
            ascii_d = result.digits_ascii
            conf = result.confidence
            method = result.method
            print(f"  Captcha {i+1}: {persian} ({ascii_d})  "
                  f"confidence={conf:.2f}  method={method}")
        except Exception as e:
            print(f"  Captcha {i+1}: FAILED ({e})")

    if n_tested > 0:
        print(f"\nNote: The results above have not been verified.")
        print("To build the template library for verification, manually check")
        print("a few captchas and use the POST /templates/{digit} endpoint.")
    else:
        print("  Could not reach the captcha URL.")
        print("  Make sure chisel is running: ./chisel client $CHISEL_ENDPOINT 1081:socks")


if __name__ == "__main__":
    main()
