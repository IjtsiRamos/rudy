#!/usr/bin/env python3
"""Download Rudy's expression-recognition models (idempotent).

Usage: python scripts/download_model.py
Normally unnecessary: the app downloads the weights automatically at
startup unless AUTO_DOWNLOAD_MODEL=false. This script exists so you can
fetch/verify them explicitly during setup.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model_download import ensure_models  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        paths = ensure_models()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    for name, path in paths.items():
        print(f"{name}: {path}")
