"""Fetch Rudy's expression-recognition models on first run.

The higher-accuracy pipeline (2027-01-01, replacing the FER2013 YOLO
classifier that read sad/angry/happy all as "happy" on whole webcam
frames) is an ONNX ensemble of models trained on real color faces:

- YuNet face detector (OpenCV Zoo, MIT): finds the face + 5 landmarks so
  the classifiers see an aligned face crop, not the whole room.
- HSEmotion EfficientNet-B2 (``enet_b2_7``, Apache-2.0 code; trained on
  AffectNet, whose own terms apply to the data): 7 expressions,
  260x260 color crop. AffectNet-7 accuracy for this family is ~65%.
- OpenCV Zoo MobileFaceNet (Apache-2.0, Progressive Teacher; trained on
  RAF-DB): 7 expressions, 112x112 landmark-aligned crop, 88.27%
  reported RAF-DB accuracy.

No credible downloadable YOLO-cls AffectNet weights were found, so the
detector runs these ONNX models through OpenCV DNN (CPU, no torch).
Downloads are pinned to exact URLs + SHA256 and verified before use.
"""

import hashlib
import os
import urllib.request
from pathlib import Path

# name -> (filename, url, sha256, size_bytes)
MODELS = {
    "yunet": (
        "face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet"
        "/resolve/main/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        232_589,
    ),
    "mobilefacenet": (
        "facial_expression_recognition_mobilefacenet_2022july.onnx",
        "https://huggingface.co/opencv/facial_expression_recognition"
        "/resolve/main/facial_expression_recognition_mobilefacenet_2022july.onnx",
        "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
        4_791_892,
    ),
    "enet_b2_7": (
        "enet_b2_7.onnx",
        "https://github.com/av-savchenko/face-emotion-recognition"
        "/raw/main/models/affectnet_emotions/onnx/enet_b2_7.onnx",
        "7863032d8c0c0bc259aa0dd7b8ebf6b607af454e7a0ea82be2b37767914ecd0f",
        30_774_088,
    ),
}

DEFAULT_MODELS_DIR = Path("models")


def models_dir() -> Path:
    return Path(os.environ.get("MODELS_DIR", str(DEFAULT_MODELS_DIR)))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(path: Path, url: str, sha256: str) -> Path:
    """Return the weights path, downloading + verifying it if missing.

    Idempotent: an existing file with the pinned hash is kept as-is.
    Raises RuntimeError with a clear message on download/hash failure;
    a partial or unverified file is never left at the target path, and an
    existing mismatched file is never overwritten.
    """
    path = Path(path)
    sha256 = sha256.lower()
    if path.is_file():
        if _sha256(path) == sha256:
            return path
        raise RuntimeError(
            f"Existing weights at {path} do not match the pinned SHA256. "
            "Refusing to overwrite them. Delete the file to re-download.")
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
            f"Could not download model weights from {url}: {exc}. "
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


def ensure_models(directory: Path | None = None) -> dict[str, Path]:
    """Download (once) and verify all pipeline models; return name->path."""
    directory = Path(directory) if directory is not None else models_dir()
    return {
        name: ensure_model(directory / filename, url, sha256)
        for name, (filename, url, sha256, _size) in MODELS.items()
    }


def model_paths(directory: Path | None = None) -> dict[str, Path]:
    """Expected local paths without downloading (for opt-out mode)."""
    directory = Path(directory) if directory is not None else models_dir()
    return {name: directory / filename
            for name, (filename, _url, _sha, _size) in MODELS.items()}


def auto_download_enabled() -> bool:
    return os.environ.get("AUTO_DOWNLOAD_MODEL", "true").strip().lower() not in (
        "0", "false", "no", "off")
