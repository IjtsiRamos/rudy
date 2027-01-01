#!/usr/bin/env python3
"""Download Rudy's default expression model weights (idempotent).

Usage: python scripts/download_model.py
Normally unnecessary: the app downloads the weights automatically on first
expression analysis unless AUTO_DOWNLOAD_MODEL=false. This script exists so
you can fetch/verify them explicitly during setup.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model_download import ensure_model  # noqa: E402

if __name__ == "__main__":
    try:
        path = ensure_model()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Expression model weights ready at {path}")
