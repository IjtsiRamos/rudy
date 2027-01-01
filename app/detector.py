import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError


@lru_cache(maxsize=1)
def model():
    from ultralytics import YOLO

    path = Path(os.environ.get("YOLO_MODEL_PATH", ""))
    if not path.is_file():
        raise RuntimeError("Configure YOLO_MODEL_PATH with a local expression classification model")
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
