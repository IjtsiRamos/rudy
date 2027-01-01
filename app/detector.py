"""Expression recognition: face first, then an ensemble of two classifiers.

Why not the old pipeline: the previous model was a YOLO11s classifier
trained on FER2013 (tight, grayscale 48px face crops) fed the *whole*
downscaled color webcam frame. Face small, background/clothing dominant,
distribution mismatch — in practice sad, angry and happy all read as
"happy". No credible downloadable YOLO-cls weights trained on real color
faces (AffectNet/RAF-DB) exist, so Rudy now runs the higher path:

1. YuNet (OpenCV Zoo) detects the largest face + 5 landmarks.
2. The face is landmark-aligned to 112x112 for OpenCV's MobileFaceNet
   expression model (RAF-DB, Apache-2.0) and square-cropped with margin
   at 224x224 (ENET_INPUT_SIZE, up to 260) for HSEmotion's EfficientNet-B2 (AffectNet, Apache-2.0).
3. Probabilities are averaged (each model also sees a horizontal flip),
   giving a top-3 the UI can show for debugging.

No face found means no guess: expression "no_face", confidence 0. The
whole frame is never classified. Models are ONNX via OpenCV DNN (CPU);
weights auto-download pinned + SHA256-verified (app/model_download.py).
"""

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)


def _env_float(name, default, low, high):
    try:
        value = float(os.environ.get(name, str(default)))
    except ValueError:
        logger.warning("Invalid %s; using default %s", name, default)
        value = float(default)
    return min(high, max(low, value))
from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
# Landmark template the MobileFaceNet model was trained with (112x112).
_ALIGN_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_lock = threading.Lock()  # OpenCV DNN nets / YuNet are not thread-safe


@dataclass
class Detection:
    expression: str
    confidence: float
    top3: list = field(default_factory=list)  # [{expression, confidence}]
    face_found: bool = False
    bbox: list | None = None  # [x, y, w, h] in frame pixels
    probabilities: dict = field(default_factory=dict)  # full 7-class vector
    inference_ms: float | None = None

    def as_dict(self):
        return {"expression": self.expression, "confidence": self.confidence,
                "top3": self.top3, "face_found": self.face_found,
                "bbox": self.bbox, "probabilities": self.probabilities,
                "inference_ms": self.inference_ms}


@lru_cache(maxsize=1)
def _load_pipeline():
    """Load YuNet + both classifiers once, downloading weights if allowed."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python-headless is not installed; install project "
            "dependencies to enable expression analysis. Chat still works."
        ) from exc
    from app import model_download

    if model_download.auto_download_enabled():
        paths = model_download.ensure_models()
    else:
        paths = model_download.model_paths()
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise RuntimeError(
                "Expression model weights missing: " + ", ".join(missing) +
                " and AUTO_DOWNLOAD_MODEL is off. Run "
                "scripts/download_model.py or enable auto-download. "
                "Chat still works without it.")
    face_detector = cv2.FaceDetectorYN_create(
        str(paths["yunet"]), "", (320, 320),
        _env_float("FACE_SCORE_THRESHOLD", 0.6, 0.0, 1.0), 0.3, 5000)
    return {
        "cv2": cv2,
        "face": face_detector,
        "mobile": cv2.dnn.readNetFromONNX(str(paths["mobilefacenet"])),
        "enet": cv2.dnn.readNetFromONNX(str(paths["enet_b2_7"])),
    }


_pipeline_failure = {"at": 0.0, "error": None}
PIPELINE_RETRY_SECONDS = 30


def _pipeline():
    """Load pipeline, but don't retry a failing download every frame."""
    try:
        return _load_pipeline()
    except RuntimeError as exc:
        now = time.monotonic()
        if _pipeline_failure["error"] is not None and \
                now - _pipeline_failure["at"] < PIPELINE_RETRY_SECONDS:
            raise RuntimeError(str(_pipeline_failure["error"])) from exc
        _pipeline_failure.update(at=now, error=exc)
        raise


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64).ravel()
    if logits.size == 0 or not np.all(np.isfinite(logits)):
        raise RuntimeError("Expression model returned invalid output")
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def ensemble_probs(mobile_probs, enet_probs, enet_weight=None):
    """Average the two models' probabilities (labels already aligned)."""
    if enet_weight is None:
        enet_weight = _env_float("ENET_WEIGHT", 0.5, 0.0, 1.0)
    enet_weight = min(1.0, max(0.0, enet_weight))
    mobile_probs = np.asarray(mobile_probs, dtype=np.float64)
    enet_probs = np.asarray(enet_probs, dtype=np.float64)
    if mobile_probs.size != len(LABELS) or enet_probs.size != len(LABELS):
        raise RuntimeError("Expression model returned unexpected class count")
    probs = (1 - enet_weight) * mobile_probs + enet_weight * enet_probs
    return probs / probs.sum()


def top_k(probs, k=3):
    order = np.argsort(probs)[::-1][:k]
    return [{"expression": LABELS[i], "confidence": float(probs[i])}
            for i in order]


def square_crop_box(bbox, width, height, margin=None):
    """Square crop around a face bbox with margin, clamped to the frame."""
    if margin is None:
        margin = _env_float("FACE_CROP_MARGIN", 0.25, 0.0, 2.0)
    x, y, w, h = (float(v) for v in bbox[:4])
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    x0 = int(min(max(cx - side / 2, 0), max(width - side, 0)))
    y0 = int(min(max(cy - side / 2, 0), max(height - side, 0)))
    x1 = int(min(x0 + side, width))
    y1 = int(min(y0 + side, height))
    return x0, y0, x1, y1


def _tta_enabled():
    return os.getenv("DETECTOR_TTA", "false")  # flip TTA doubles classifier cost; opt-in.strip().lower() not in ("0","false","no","off")


def _mobile_probs(cv2, net, aligned_bgr):
    """MobileFaceNet 112x112; flip TTA as one batch of 2 (faster)."""
    images = [aligned_bgr] + ([cv2.flip(aligned_bgr, 1)] if _tta_enabled() else [])
    blobs = []
    for image in images:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        blobs.append(cv2.dnn.blobFromImage(
            rgb, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=False))
    net.setInput(np.concatenate(blobs, axis=0))
    out = np.asarray(net.forward())
    return np.mean([softmax(row) for row in out.reshape(len(images), -1)], axis=0)


def _enet_probs(cv2, net, crop_bgr):
    """HSEmotion EfficientNet-B2 260x260; flip TTA as one batch of 2."""
    images = [crop_bgr] + ([cv2.flip(crop_bgr, 1)] if _tta_enabled() else [])
    blobs = []
    for image in images:
        size = int(_env_float("ENET_INPUT_SIZE", 224, 96, 260))
        rgb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                         (size, size)).astype(np.float32) / 255.0
        rgb = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        blobs.append(np.transpose(rgb, (2, 0, 1)).astype(np.float32))
    net.setInput(np.stack(blobs))
    out = np.asarray(net.forward())
    return np.mean([softmax(row) for row in out.reshape(len(images), -1)], axis=0)


def _analyze_bgr(image_bgr):
    """Return Detection for a BGR frame (largest face wins)."""
    pipe = _pipeline()
    cv2 = pipe["cv2"]
    height, width = image_bgr.shape[:2]
    with _lock:
        pipe["face"].setInputSize((width, height))
        _retval, faces = pipe["face"].detect(image_bgr)
        if faces is None or len(faces) == 0:
            return Detection("no_face", 0.0, [], False, None)
        face = max(faces, key=lambda f: f[2] * f[3])
        if face[2] <= 2 or face[3] <= 2:
            return Detection("no_face", 0.0, [], False, None)
        bbox = [int(round(v)) for v in face[:4]]
        landmarks = face[4:14].reshape(5, 2).astype(np.float32)
        matrix, _inliers = cv2.estimateAffinePartial2D(
            landmarks, _ALIGN_TEMPLATE, method=cv2.LMEDS)
        if matrix is not None:
            aligned = cv2.warpAffine(image_bgr, matrix, (112, 112))
        else:  # landmarks unusable: plain square crop resized
            x0, y0, x1, y1 = square_crop_box(bbox, width, height, margin=0.1)
            aligned = cv2.resize(image_bgr[y0:y1, x0:x1], (112, 112))
        x0, y0, x1, y1 = square_crop_box(bbox, width, height)
        crop = image_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return Detection("no_face", 0.0, [], False, None)
        probs = ensemble_probs(
            _mobile_probs(cv2, pipe["mobile"], aligned),
            _enet_probs(cv2, pipe["enet"], crop))
    ranked = top_k(probs)
    return Detection(ranked[0]["expression"], ranked[0]["confidence"],
                     ranked, True, bbox,
                     {label: float(probs[i]) for i, label in enumerate(LABELS)})


def detect_detailed(data: bytes) -> Detection:
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > 4_000_000:
                raise ValueError("Image is too large")
            rgb = np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc
    started = time.perf_counter()
    result = _analyze_bgr(rgb[:, :, ::-1].copy())  # RGB -> BGR for OpenCV
    result.inference_ms = round((time.perf_counter() - started) * 1000, 1)
    return result


def detect(data: bytes):
    """Back-compat tuple API: (expression, confidence)."""
    result = detect_detailed(data)
    return result.expression, result.confidence
