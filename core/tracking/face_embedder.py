import logging
import os
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
SFACE_DEFAULT_FILENAME = "face_recognition_sface_2021dec.onnx"
_SFACE_DOWNLOAD_LOCK = threading.Lock()


class FaceEmbedder:
    """Lightweight OpenCV SFace face embedder with graceful fallback."""

    def __init__(self, model_path=None, auto_download=True):
        self.recognizer = None
        self._lock = threading.Lock()

        resolved_path = Path(
            model_path
            or os.getenv("SFACE_MODEL_PATH")
            or (Path(__file__).resolve().parent.parent.parent / SFACE_DEFAULT_FILENAME)
        )
        self.model_path = resolved_path

        if not hasattr(cv2, "FaceRecognizerSF"):
            logger.warning("OpenCV build does not include FaceRecognizerSF; re-ID disabled.")
            return

        try:
            with _SFACE_DOWNLOAD_LOCK:
                if not resolved_path.exists():
                    if not auto_download:
                        logger.info("SFace model not present and auto_download is disabled.")
                        return
                    logger.info("Downloading OpenCV SFace model for video face re-identification...")
                    resolved_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_path = resolved_path.with_suffix(".tmp")
                    try:
                        urllib.request.urlretrieve(SFACE_MODEL_URL, str(tmp_path))
                        tmp_path.replace(resolved_path)
                        logger.info("SFace model downloaded successfully.")
                    except Exception:
                        tmp_path.unlink(missing_ok=True)
                        raise

            self.recognizer = cv2.FaceRecognizerSF.create(str(resolved_path), "")
            logger.info("OpenCV SFace FaceEmbedder initialized successfully.")
        except Exception as exc:
            logger.warning(f"Failed to initialize SFace FaceEmbedder: {exc}. Falling back to IoU tracking.")
            self.recognizer = None

    @property
    def is_available(self) -> bool:
        return self.recognizer is not None

    def extract(self, frame, bbox) -> np.ndarray | None:
        if self.recognizer is None or frame is None:
            return None

        frame_h, frame_w = frame.shape[:2]
        x, y, w, h = [int(v) for v in bbox]
        if w <= 0 or h <= 0:
            return None

        pad_x = int(round(w * 0.12))
        pad_y = int(round(h * 0.12))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(frame_w, x + w + pad_x)
        y2 = min(frame_h, y + h + pad_y)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return None

        resized = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
        try:
            with self._lock:
                feat = self.recognizer.feature(resized)
        except Exception as exc:
            logger.debug(f"SFace feature extraction failed: {exc}")
            return None

        vec = np.asarray(feat, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            return None
        return vec / norm

    @staticmethod
    def similarity(emb_a: np.ndarray | None, emb_b: np.ndarray | None) -> float:
        if emb_a is None or emb_b is None:
            return -1.0
        a = np.asarray(emb_a, dtype=np.float32).reshape(-1)
        b = np.asarray(emb_b, dtype=np.float32).reshape(-1)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-8:
            return -1.0
        return float(np.dot(a, b) / denom)
