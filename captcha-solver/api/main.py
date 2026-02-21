"""FastAPI server for the TCI captcha solver.

Provides a REST API that can be consumed by Node.js, PHP, Go, C#, and
any other HTTP client. The API is intentionally simple and stateless.

Endpoints:
    POST /solve              - Solve a captcha from image data
    POST /solve/url          - Solve a captcha from URL
    POST /templates/{digit}  - Add a digit template
    GET  /health             - Health check

Authentication: None (internal use only, no WAF).
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Add parent dir to path when running as script
sys.path.insert(0, str(Path(__file__).parent.parent))

from solver.recognize import CaptchaSolver, SolveResult
from solver.model import to_persian, from_persian_arabic

# ─── URL allowlist ────────────────────────────────────────────────────────
# Set CAPTCHA_ALLOWED_HOSTS to a comma-separated list of hostnames that
# /solve/url is permitted to fetch from.  Empty = allow all (default for
# fully-internal deployments with no external network access).
_ALLOWED_HOSTS_RAW = os.environ.get("CAPTCHA_ALLOWED_HOSTS", "")
ALLOWED_HOSTS: frozenset[str] = (
    frozenset(h.strip() for h in _ALLOWED_HOSTS_RAW.split(",") if h.strip())
    if _ALLOWED_HOSTS_RAW
    else frozenset()   # empty = unrestricted (trust the internal network)
)
ALLOWED_SCHEMES = frozenset({"http", "https"})


def _validate_url(url: str) -> None:
    """Raise HTTPException 422 if the URL is not safe to fetch."""
    try:
        parsed = urlparse(url)
    except Exception:
        raise HTTPException(status_code=422, detail="Malformed URL")
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise HTTPException(
            status_code=422,
            detail=f"URL scheme '{parsed.scheme}' not allowed; use http or https",
        )
    if ALLOWED_HOSTS and parsed.hostname not in ALLOWED_HOSTS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Host '{parsed.hostname}' is not in the allowed-hosts list. "
                "Set CAPTCHA_ALLOWED_HOSTS env var to permit it."
            ),
        )

app = FastAPI(
    title="TCI Captcha Solver",
    description="Internal REST API for solving TCI panel captchas",
    version="1.0.0",
)

# Allow CORS for browser client-side use
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global solver instance (loaded once on startup)
_solver: Optional[CaptchaSolver] = None


def get_solver() -> CaptchaSolver:
    global _solver
    if _solver is None:
        model_path = os.environ.get("CAPTCHA_MODEL_PATH")
        template_dir = os.environ.get("CAPTCHA_TEMPLATE_DIR")
        _solver = CaptchaSolver(
            model_path=model_path,
            template_dir=template_dir,
        )
    return _solver


# ─── Request/Response models ────────────────────────────────────────────────

class SolveRequest(BaseModel):
    """Request body for /solve endpoint."""
    image: str        # base64-encoded image data (JPEG or PNG)
    n_digits: Optional[int] = None  # expected digit count (5-7), auto if None


class SolveUrlRequest(BaseModel):
    """Request body for /solve/url endpoint."""
    url: str          # URL of the captcha image
    proxy: Optional[str] = None   # SOCKS/HTTP proxy URL
    n_digits: Optional[int] = None


class SolveResponse(BaseModel):
    """Response from /solve and /solve/url endpoints."""
    digits: str           # Persian digits: '۳۵۱۹'
    digits_ascii: str     # ASCII digits:   '3519'
    confidence: float     # 0.0 to 1.0
    method: str           # 'crnn', 'template', or 'failed'
    success: bool         # True if solved with sufficient confidence


class AddTemplateRequest(BaseModel):
    """Request body for adding a template."""
    image: str        # base64-encoded captcha image
    n_digits: Optional[int] = None
    digit_index: int = 0  # position of the digit to extract (0-based)


# ─── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Health check endpoint."""
    solver = get_solver()
    model_loaded = solver._ensure_model_loaded()
    templates = solver._ensure_templates_loaded()
    template_counts = {k: len(v) for k, v in templates.items()}
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "template_counts": template_counts,
        "total_templates": sum(template_counts.values()),
    }


@app.post("/solve", response_model=SolveResponse)
async def solve(request: SolveRequest):
    """Solve a captcha from a base64-encoded image.

    The image should be the raw captcha JPEG or PNG, base64-encoded.
    """
    try:
        image_bytes = base64.b64decode(request.image)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image data")

    try:
        result = get_solver().solve(image_bytes, n_digits=request.n_digits)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Solver error: {e}")

    return SolveResponse(
        digits=result.digits,
        digits_ascii=result.digits_ascii,
        confidence=result.confidence,
        method=result.method,
        success=result.method != "failed" and result.confidence >= 0.4,
    )


@app.post("/solve/upload", response_model=SolveResponse)
async def solve_upload(
    file: UploadFile = File(...),
    n_digits: Optional[int] = Form(None),
):
    """Solve a captcha from a file upload (multipart/form-data)."""
    image_bytes = await file.read()
    try:
        result = get_solver().solve(image_bytes, n_digits=n_digits)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Solver error: {e}")

    return SolveResponse(
        digits=result.digits,
        digits_ascii=result.digits_ascii,
        confidence=result.confidence,
        method=result.method,
        success=result.method != "failed" and result.confidence >= 0.4,
    )


@app.post("/solve/url", response_model=SolveResponse)
async def solve_from_url(request: SolveUrlRequest):
    """Fetch a captcha from URL and solve it.

    Supports HTTP/HTTPS proxies and SOCKS5 proxies.
    Only http:// and https:// URLs are accepted. Optionally restrict
    permitted hosts via the CAPTCHA_ALLOWED_HOSTS environment variable.
    """
    _validate_url(request.url)
    try:
        result = get_solver().solve_from_url(
            request.url,
            proxy=request.proxy,
            n_digits=request.n_digits,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fetch/solve error: {e}")

    return SolveResponse(
        digits=result.digits,
        digits_ascii=result.digits_ascii,
        confidence=result.confidence,
        method=result.method,
        success=result.method != "failed" and result.confidence >= 0.4,
    )


@app.post("/templates/{digit}")
async def add_template(
    digit: str,
    request: AddTemplateRequest,
):
    """Add a new digit template to the library.

    Used to manually grow the template library for improved accuracy.
    Provide the captcha image and specify which digit it contains and
    its position in the captcha.

    Example: POST /templates/5
    Body: { "image": "<base64>", "n_digits": 6, "digit_index": 2 }
    """
    if digit not in "0123456789":
        raise HTTPException(
            status_code=400,
            detail="Digit must be 0-9 (ASCII)",
        )

    try:
        image_bytes = base64.b64decode(request.image)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image")

    try:
        saved_path = get_solver().add_template(
            digit_char=digit,
            source=image_bytes,
            n_digits=request.n_digits,
            digit_index=request.digit_index,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Template error: {e}")

    # Reset cached templates so next call reloads
    get_solver()._templates = None

    return {
        "status": "added",
        "digit": digit,
        "saved_to": str(saved_path),
    }


# ─── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host=host, port=port, log_level="info")
