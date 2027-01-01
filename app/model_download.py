"""Fetch the default YOLO expression-classification weights on first run.

Default model: one checkpoint from the YOLO11s FER2013 ensemble published at
https://huggingface.co/reskyayu/fer2013-yolo11s-ensemble
(weights/modelA_yolo11s_96.pt, trained at 96px; ensemble test accuracy
70.41% on FER2013, classes angry/disgust/fear/happy/neutral/sad/surprise).
The publisher states no explicit license for the weights; Ultralytics YOLO
itself is AGPL-3.0. Treat this as a personal-POC default and replace it with
your own trained weights (YOLO_MODEL_PATH) for anything beyond that.

Safety: .pt files are pickle-based and loading one can execute code, so the
download is pinned to an exact URL + SHA256 and verified before use. Only
download weights from sources you trust.
"""

import hashlib
import os
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/reskyayu/fer2013-yolo11s-ensemble"
    "/resolve/main/weights/modelA_yolo11s_96.pt"
)
MODEL_SHA256 = "6673e995bb830f76ed10be7c9b28da4b2d5eedfdf429f3308cbf2807676d4e2f"
MODEL_SIZE = 11_036_994
DEFAULT_MODEL_PATH = Path("models/expression.pt")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(path: Path | None = None, url: str | None = None,
                 sha256: str | None = None) -> Path:
    """Return the weights path, downloading + verifying it if missing.

    Idempotent: an existing file with the pinned hash is kept as-is.
    Raises RuntimeError with a clear message on download/hash failure;
    a partial or unverified file is never left at the target path.
    """
    path = Path(path) if path is not None else Path(
        os.environ.get("YOLO_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    url = url or os.environ.get("YOLO_MODEL_URL", MODEL_URL)
    sha256 = (sha256 or os.environ.get("YOLO_MODEL_SHA256", MODEL_SHA256)).lower()

    if path.is_file():
        if _sha256(path) == sha256:
            return path
        raise RuntimeError(
            f"Existing weights at {path} do not match the pinned SHA256. "
            "Refusing to overwrite them. Delete the file to re-download, or "
            "set YOLO_MODEL_SHA256 to your own model's hash.")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "rudy-poc"})
        with urllib.request.urlopen(request) as response, tmp.open("wb") as out:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                out.write(chunk)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download expression model weights from {url}: {exc}. "
            "Check your connection, or place weights manually at "
            f"{path} (see README).") from exc

    actual = _sha256(tmp)
    if actual != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded weights failed SHA256 verification "
            f"(expected {sha256}, got {actual}). File discarded; "
            "the source may have changed — see README.")
    tmp.replace(path)  # atomic on same filesystem
    return path


def auto_download_enabled() -> bool:
    return os.environ.get("AUTO_DOWNLOAD_MODEL", "true").strip().lower() not in (
        "0", "false", "no", "off")
