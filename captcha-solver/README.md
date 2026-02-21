# captcha-solver

Computer-vision based solver for the TCI panel captcha (`https://internet.tci.ir/panel/captcha/`).

The captcha is a 306×64 JPEG with **5–7 Persian/Arabic digits** rendered in a dark-blue colour on a white background. Random noise (≈1 px lines, ≈2 px dots) is overlaid on every image.

---

## How it works

```
Raw JPEG  →  Preprocess  →  CRNN model  →  Digit string
                 │               │
                 │         (if unavailable)
                 │               ↓
                 └──────  Template matching
```

1. **Preprocessing** (`solver/preprocess.py`)  
   Converts the image to binary, then removes noise using connected-component analysis: dots with area ≤ 20 px and components with aspect ratio > 8 are discarded.

2. **CRNN model** (`solver/model.py`)  
   A CNN+BiLSTM sequence model trained with CTC loss. It accepts the full cleaned image (no per-character segmentation required) and outputs a digit string directly.

3. **Template matching** (`solver/template.py`) — fallback  
   If the model file is absent or its confidence is low, the solver falls back to column-projection segmentation followed by per-character template comparison.  
   Templates are stored in `data/templates/{digit}/` and contributed by the user.

4. **REST API** (`api/main.py`)  
   A FastAPI service that wraps the solver. Any language can call it over HTTP.

5. **JS client** (`clients/js/`)  
   Thin TypeScript-typed wrapper around the HTTP API, usable from Node.js or the browser.

---

## Quick start

### 1. Install dependencies

```bash
pip install -r captcha-solver/requirements.txt
# Persian/Arabic fonts (if not already installed)
sudo apt-get install fonts-farsiweb
```

### 2. Add your own fonts (recommended)

Copy any `.ttf`/`.otf` files with Persian digit glyphs into:

```
captcha-solver/data/fonts/
```

The `FONT_PATHS` in `solver/generate.py` will pick them up automatically.  
They will also be used to generate more realistic synthetic training data.

### 3. Generate synthetic training data

```bash
cd captcha-solver
python3 -c "
from solver.generate import generate_dataset
generate_dataset('data/synthetic', n_samples=10000)
"
```

### 4. Train the model

```bash
cd captcha-solver
python3 -m solver.train \
  --data-dir data/synthetic \
  --output   data/model.pt \
  --epochs   50
```

Training on CPU: ~2–3 min per epoch for 10 000 samples.  
Training on GPU: ~15 s per epoch.

The model is saved whenever validation accuracy improves.  
A GPU with ≥2 GB VRAM is enough; CPU training converges in ~30 epochs.

### 5. Start the API server

```bash
cd captcha-solver
uvicorn api.main:app --host 0.0.0.0 --port 8080
```

Or with Docker (see Dockerfile in this directory).

### 6. Solve captchas

**Python:**
```python
from solver.recognize import CaptchaSolver

solver = CaptchaSolver()                       # loads data/model.pt automatically

# From URL (needs chisel SOCKS proxy running on :1081)
result = solver.solve_from_url(
    "https://internet.tci.ir/panel/captcha/",
    proxy="socks5://127.0.0.1:1081",
)
print(result.digits)        # e.g. '۳۵۱۹۲۷'
print(result.digits_ascii)  # e.g. '351927'
print(result.confidence)    # e.g. 0.91
```

**Node.js / JavaScript:**
```js
const { CaptchaSolverClient } = require('@tci-tools/captcha-solver-client');
const client = new CaptchaSolverClient('http://localhost:8080');

const result = await client.solveFromUrl(
  'https://internet.tci.ir/panel/captcha/',
  { proxy: 'socks5://127.0.0.1:1081' }
);
console.log(result.digits_ascii); // '351927'
```

**PHP / Go / C# / any language** — just call the HTTP API:
```
POST http://localhost:8080/solve/url
Content-Type: application/json

{ "url": "https://internet.tci.ir/panel/captcha/", "proxy": "socks5://127.0.0.1:1081" }
```

---

## API reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET    | `/health` | Status, loaded model, template counts |
| POST   | `/solve`  | Solve from base64-encoded image |
| POST   | `/solve/upload` | Solve from multipart file upload |
| POST   | `/solve/url` | Fetch + solve from URL (supports proxy) |
| POST   | `/templates/{digit}` | Add a labeled digit template |

### POST /solve

```json
{
  "image": "<base64-encoded JPEG/PNG>",
  "n_digits": 6
}
```

### POST /solve/url

```json
{
  "url":     "https://internet.tci.ir/panel/captcha/",
  "proxy":   "socks5://127.0.0.1:1081",
  "n_digits": null
}
```

### Response (all /solve* endpoints)

```json
{
  "digits":       "۳۵۱۹۲۷",
  "digits_ascii": "351927",
  "confidence":   0.91,
  "method":       "crnn",
  "success":      true
}
```

---

## Template library (manual contribution)

When the model is uncertain, you can grow the template library:

```bash
# Via HTTP API
curl -X POST http://localhost:8080/templates/5 \
  -H 'Content-Type: application/json' \
  -d '{
    "image": "<base64 of the full captcha>",
    "n_digits": 6,
    "digit_index": 2
  }'
```

Templates are stored as PNG files under `data/templates/{digit}/`.  
Commit them to the repository so the whole team benefits.

---

## Project layout

```
captcha-solver/
├── solver/
│   ├── preprocess.py   Image cleaning & noise removal
│   ├── model.py        CRNN architecture + CTC decoder
│   ├── generate.py     Synthetic captcha generator
│   ├── train.py        Training loop (PyTorch + CTC loss)
│   ├── template.py     Template-matching fallback
│   └── recognize.py    High-level CaptchaSolver class
├── api/
│   └── main.py         FastAPI REST service
├── clients/
│   └── js/
│       ├── index.js    Node.js / browser client (CJS)
│       ├── index.mjs   ES module re-export
│       └── index.d.ts  TypeScript declarations
├── data/
│   ├── fonts/          Drop extra .ttf/.otf files here
│   ├── templates/      Labeled digit templates (0/–9/)
│   └── model.pt        Trained model (generated, not committed)
├── samples/            30 real captcha images for testing
├── scripts/
│   └── quickstart.py   One-shot: generate → train → test
└── requirements.txt
```

---

## SOCKS proxy setup

The captcha endpoint is on an internal network.  Use **chisel** to forward it:

```bash
# Download chisel (one-time)
curl -L https://github.com/jpillora/chisel/releases/latest/download/chisel_*_linux_amd64.gz \
  | gunzip > /usr/local/bin/chisel && chmod +x /usr/local/bin/chisel

# Start SOCKS5 proxy on :1081
chisel client $CHISEL_ENDPOINT 1081:socks
```

Then pass `proxy: "socks5://127.0.0.1:1081"` to any solve call.
