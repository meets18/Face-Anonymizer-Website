# pyrefly: ignore [missing-import]
import cv2
import logging
import threading
import urllib.request
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from core.models.face import Face

logger = logging.getLogger(__name__)
_MODEL_DOWNLOAD_LOCK = threading.Lock()


class FaceDetector:
    def __init__(self):
        self.frontal_detector = None
        self.frontal_alt_detector = None
        self.profile_detector = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            cascade_dir = cv2.data.haarcascades
            self.frontal_detector = cv2.CascadeClassifier(
                cascade_dir + "haarcascade_frontalface_default.xml"
            )
            self.frontal_alt_detector = cv2.CascadeClassifier(
                cascade_dir + "haarcascade_frontalface_alt2.xml"
            )
            self.profile_detector = cv2.CascadeClassifier(
                cascade_dir + "haarcascade_profileface.xml"
            )
        self.next_id = 0
        self.mp_detector = None
        self._lock = threading.Lock()

        try:
            model_path = Path(__file__).resolve().parent.parent.parent / "blaze_face_short_range.tflite"
            with _MODEL_DOWNLOAD_LOCK:
                if not model_path.exists():
                    logger.info("Downloading MediaPipe face detection model...")
                    url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_path = model_path.with_suffix(".tmp")
                    urllib.request.urlretrieve(url, str(tmp_path))
                    tmp_path.replace(model_path)
                    logger.info("MediaPipe model downloaded successfully.")

            base_options = python.BaseOptions(model_asset_path=str(model_path))
            options = vision.FaceDetectorOptions(base_options=base_options)
            self.mp_detector = vision.FaceDetector.create_from_options(options)
            logger.info("MediaPipe Face Detector initialized successfully.")
        except Exception as e:
            logger.warning(f"Failed to initialize MediaPipe Face Detector: {e}. Falling back to Haar Cascades.")
            self.mp_detector = None

    def close(self):
        with self._lock:
            if self.mp_detector is not None:
                try:
                    self.mp_detector.close()
                except Exception:
                    pass
                self.mp_detector = None

    def _run_detector(self, detector, image, *, scale_factor, min_neighbors):
        boxes = detector.detectMultiScale(
            image,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(28, 28),
        )
        return [tuple(int(value) for value in box) for box in boxes]

    def _rotate_image(self, image, angle):
        height, width = image.shape[:2]
        center = (width / 2, height / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated, matrix

    def _unrotate_box(self, bbox, matrix):
        x, y, w, h = bbox
        corners = [
            (x, y),
            (x + w, y),
            (x, y + h),
            (x + w, y + h),
        ]

        inverse_matrix = cv2.invertAffineTransform(matrix)
        original_points = []
        for corner_x, corner_y in corners:
            mapped_x = (
                inverse_matrix[0, 0] * corner_x
                + inverse_matrix[0, 1] * corner_y
                + inverse_matrix[0, 2]
            )
            mapped_y = (
                inverse_matrix[1, 0] * corner_x
                + inverse_matrix[1, 1] * corner_y
                + inverse_matrix[1, 2]
            )
            original_points.append((mapped_x, mapped_y))

        xs = [point[0] for point in original_points]
        ys = [point[1] for point in original_points]
        left = int(round(min(xs)))
        top = int(round(min(ys)))
        right = int(round(max(xs)))
        bottom = int(round(max(ys)))
        return left, top, right - left, bottom - top

    def _clip_box(self, bbox, width, height):
        x, y, w, h = bbox
        x = max(0, x)
        y = max(0, y)
        right = min(width, x + w)
        bottom = min(height, y + h)

        clipped_width = right - x
        clipped_height = bottom - y
        if clipped_width <= 0 or clipped_height <= 0:
            return None
        return x, y, clipped_width, clipped_height

    def _iou(self, box_a, box_b):
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        a_right = ax + aw
        a_bottom = ay + ah
        b_right = bx + bw
        b_bottom = by + bh

        inter_left = max(ax, bx)
        inter_top = max(ay, by)
        inter_right = min(a_right, b_right)
        inter_bottom = min(a_bottom, b_bottom)

        inter_width = max(0, inter_right - inter_left)
        inter_height = max(0, inter_bottom - inter_top)
        intersection = inter_width * inter_height
        if intersection == 0:
            return 0.0

        area_a = aw * ah
        area_b = bw * bh
        union = area_a + area_b - intersection
        return intersection / union if union else 0.0

    def _deduplicate(self, boxes):
        deduped = []
        for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
            if any(self._iou(box, existing) > 0.35 for existing in deduped):
                continue
            deduped.append(box)
        return deduped

    def detect(self, image, max_width=None):
        orig_height, orig_width = image.shape[:2]
        scale = 1.0
        work_image = image
        if max_width is not None and orig_width > max_width:
            scale = max_width / float(orig_width)
            work_height = max(1, int(round(orig_height * scale)))
            work_image = cv2.resize(image, (int(max_width), work_height), interpolation=cv2.INTER_AREA)

        inv_scale = 1.0 / scale
        next_id = 0

        # 1. Try MediaPipe detector first
        if self.mp_detector is not None:
            try:
                rgb_image = cv2.cvtColor(work_image, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
                with self._lock:
                    if self.mp_detector is None:
                        raise RuntimeError("MediaPipe detector has been closed.")
                    result = self.mp_detector.detect(mp_image)

                detected_faces = []
                for detection in result.detections:
                    box = detection.bounding_box
                    raw_bbox = (
                        int(round(box.origin_x * inv_scale)),
                        int(round(box.origin_y * inv_scale)),
                        int(round(box.width * inv_scale)),
                        int(round(box.height * inv_scale)),
                    )
                    clipped = self._clip_box(raw_bbox, orig_width, orig_height)
                    if clipped is None:
                        continue
                    confidence = float(detection.categories[0].score) if detection.categories else 1.0

                    face = Face(next_id, clipped, confidence=confidence)
                    detected_faces.append(face)
                    next_id += 1
                self.next_id = next_id
                return detected_faces
            except Exception as e:
                logger.error(f"Error during MediaPipe detection: {e}. Running fallback Cascades.")

        # 2. Local fallback using tuned OpenCV Haar Cascades (OpenCV 4.x)
        if (
            self.frontal_detector is None
            or self.frontal_alt_detector is None
            or self.profile_detector is None
        ):
            return []

        gray = cv2.cvtColor(work_image, cv2.COLOR_BGR2GRAY)
        normalized = cv2.equalizeHist(gray)
        height, width = normalized.shape[:2]

        detections = []
        detector_runs = [
            (self.frontal_detector, normalized, 1.10, 6),
            (self.frontal_alt_detector, normalized, 1.05, 6),
            (self.profile_detector, normalized, 1.10, 5),
            (self.profile_detector, cv2.flip(normalized, 1), 1.10, 5),
        ]

        for detector, source, scale_factor, min_neighbors in detector_runs:
            boxes = self._run_detector(
                detector,
                source,
                scale_factor=scale_factor,
                min_neighbors=min_neighbors,
            )
            for x, y, w, h in boxes:
                if source is normalized:
                    detections.append((x, y, w, h))
                else:
                    detections.append((width - (x + w), y, w, h))

        # Tune rotation passes to be very strict to avoid false positives
        for angle in (-10, 10):
            rotated, matrix = self._rotate_image(normalized, angle)
            for detector in (self.frontal_detector, self.frontal_alt_detector):
                boxes = self._run_detector(
                    detector,
                    rotated,
                    scale_factor=1.10,
                    min_neighbors=6,
                )
                for box in boxes:
                    restored_box = self._clip_box(
                        self._unrotate_box(box, matrix),
                        width,
                        height,
                    )
                    if restored_box is not None:
                        detections.append(restored_box)

        unique_boxes = self._deduplicate(detections)

        detected_faces = []
        for x, y, w, h in unique_boxes:
            scaled_box = (
                int(round(x * inv_scale)),
                int(round(y * inv_scale)),
                int(round(w * inv_scale)),
                int(round(h * inv_scale)),
            )
            clipped = self._clip_box(scaled_box, orig_width, orig_height)
            if clipped is None:
                continue
            face = Face(next_id, clipped)
            detected_faces.append(face)
            next_id += 1

        self.next_id = next_id
        return detected_faces
