# data/fonts

Drop `.ttf` or `.otf` font files here that contain **Persian/Arabic digit glyphs** (U+06F0–U+06F9 or U+0660–U+0669).

These fonts are used by `solver/generate.py` when generating synthetic training data.  The more fonts you add that match the fonts the real captcha server uses, the better the trained model will generalise.

## Identifying which fonts the server uses

1. Download ~50 captchas and visually compare the digit shapes against common Persian fonts.
2. Render each candidate font at several sizes with `solver/generate.py` and do a pixel-level diff against real samples.

## Common Persian/Arabic fonts to try

| Font name | Package / source |
|-----------|-----------------|
| Titr      | `fonts-farsiweb` (Ubuntu) |
| Nazli     | `fonts-farsiweb` (Ubuntu) |
| Homa      | `fonts-farsiweb` (Ubuntu) |
| Yekan     | https://github.com/rastikerdar/vazir-font |
| Vazir     | https://github.com/rastikerdar/vazir-font |
| IRANSans  | commercial |

## Fallback (system fonts)

If this directory is empty, `generate.py` automatically falls back to any
Persian-capable fonts found in the system font paths (e.g. `/usr/share/fonts/truetype/farsiweb/`).
