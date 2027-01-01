import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError


@lru_cache(maxsize=1)
def model():
    path = Path(os.environ.get("YOLO_MODEL_PATH", "models/expression.pt"))
    if not path.is_file():
        from app.model_download import auto_download_enabled, ensure_model

        if auto_download_enabled():
            # First run: fetch the pinned default weights (URL + SHA256
            # verified) so local setup needs no manual model hunting.
            # Opt out with AUTO_DOWNLOAD_MODEL=false.
            path = ensure_model(path)
        else:
            # Graceful degradation: chat keeps working; expression analysis
            # reports clearly instead of faking a prediction.
            raise RuntimeError(
                f"Expression model weights not found at {path} and "
                "AUTO_DOWNLOAD_MODEL is off. Run scripts/download_model.py "
                "or set YOLO_MODEL_PATH (see README). "
                "Chat still works without it."
            )
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed; install project dependencies "
            "to enable expression analysis. Chat still works without it."
        ) from exc
    return YOLO(str(path))


def detect(data: bytes):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > 4_000_000:
                raise ValueError("Image is too large")
            image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc
    result = model().predict(image, verbose=False)[0]
    if result.probs is None:
        raise RuntimeError("The YOLO model must be an expression classification model")
    index = result.probs.top1
    confidence = float(result.probs.top1conf)
    return str(result.names[index]).lower(), confidence
