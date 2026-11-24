import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2

from core.anomy.blur import apply_blur
from core.anomy.mask import apply_mask
from core.anomy.pixelate import apply_pixelation
from core.detection.face_detector import FaceDetector
from core.models.face import Face
from core.tracking.face_embedder import FaceEmbedder
from core.tracking.face_tracker import FaceTracker

logger = logging.getLogger(__name__)


def resolve_ffmpeg_binary() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg is required for video processing. Install system ffmpeg or imageio-ffmpeg."
        ) from exc


def _apply_filter(frame, faces, selected_ids, mode="blur", options=None):
    if not faces or not selected_ids:
        return frame

    selected_set = set(selected_ids)
    if not any(face.id in selected_set for face in faces):
        return frame

    process_options = options or {}
    if mode == "blur":
        return apply_blur(frame, faces, selected_set)
    if mode == "pixelate":
        return apply_pixelation(frame, faces, selected_set, process_options)
    if mode == "mask":
        return apply_mask(frame, faces, selected_set, process_options)
    return frame


class VideoProcessor:
    """Video face analysis (tracking + re-ID + caching) and FFmpeg-backed anonymization renderer."""

    def __init__(
        self,
        detector: FaceDetector | None = None,
        embedder: FaceEmbedder | None = None,
        detection_max_width: int = 640,
    ):
        self._detector = detector
        self._embedder = embedder
        self.detection_max_width = detection_max_width

    def _get_detector(self) -> FaceDetector:
        if self._detector is None:
            self._detector = FaceDetector()
        return self._detector

    def _get_embedder(self) -> FaceEmbedder:
        if self._embedder is None:
            self._embedder = FaceEmbedder()
        return self._embedder

    @staticmethod
    def probe_video(video_path: str | Path, max_duration_seconds: float | None = None) -> dict:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open video file. Please upload a valid MP4, MOV, WEBM, MKV, or AVI.")

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise ValueError("Video contains no readable frames.")

            if width <= 0 or height <= 0:
                height, width = first_frame.shape[:2]
            if fps <= 0.0 or fps > 240.0:
                fps = 25.0

            duration_seconds = (frame_count / fps) if frame_count > 0 else 0.0
            if max_duration_seconds is not None and duration_seconds > max_duration_seconds:
                raise ValueError(
                    f"Video duration ({duration_seconds:.1f}s) exceeds the maximum allowed {int(max_duration_seconds)}s."
                )

            return {
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "frame_count": frame_count,
                "duration_seconds": round(duration_seconds, 2),
            }
        finally:
            cap.release()

    def analyze_video(
        self,
        video_path: str | Path,
        file_id: str,
        thumbnail_dir: str | Path,
        cache_path: str | Path,
        max_duration_seconds: float | None = None,
        progress_cb=None,
    ) -> dict:
        metadata = self.probe_video(video_path, max_duration_seconds=max_duration_seconds)
        fps = metadata["fps"]
        expected_frames = metadata["frame_count"]

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open video file for analysis.")

        detector = self._get_detector()
        tracker = FaceTracker(
            use_reid=True,
            embedder=self._get_embedder(),
            capture_thumbnails=True,
        )
        frame_records: dict[int, list[list[int]]] = {}
        actual_frames = 0
        last_reported = -1

        try:
            if progress_cb:
                progress_cb(2, "Scanning video frames for faces...")

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                detections = detector.detect(frame, max_width=self.detection_max_width)
                tracked = tracker.update(frame, actual_frames, detections)

                if tracked:
                    frame_records[actual_frames] = [
                        [int(f.id), int(f.bbox[0]), int(f.bbox[1]), int(f.bbox[2]), int(f.bbox[3])]
                        for f in tracked
                    ]

                actual_frames += 1
                if progress_cb and expected_frames > 0:
                    pct = min(88, int((actual_frames / expected_frames) * 86) + 2)
                    if pct >= last_reported + 2:
                        last_reported = pct
                        progress_cb(pct, f"Scanning frames ({actual_frames}/{expected_frames})...")

                if max_duration_seconds is not None and (actual_frames / fps) > (max_duration_seconds + 1.0):
                    raise ValueError(
                        f"Video duration exceeds the maximum allowed {int(max_duration_seconds)}s."
                    )

            if actual_frames == 0:
                raise ValueError("No readable frames were found in the video.")

            metadata["frame_count"] = actual_frames
            metadata["duration_seconds"] = round(actual_frames / fps, 2)

            if progress_cb:
                progress_cb(90, "Grouping matching faces across frames...")

            remapped_frames, identities = tracker.consolidate_identities(frame_records)

            thumb_root = Path(thumbnail_dir)
            thumb_root.mkdir(parents=True, exist_ok=True)
            stem = Path(file_id).stem

            faces_payload = []
            for identity in identities:
                face_id = identity["id"]
                thumb_name = f"thumb_{stem}_face_{face_id}.jpg"
                thumb_path = thumb_root / thumb_name
                crop = identity.get("best_crop")
                thumbnail_url = ""
                if crop is not None:
                    if cv2.imwrite(str(thumb_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
                        thumbnail_url = f"/thumbnails/{thumb_name}"

                faces_payload.append(
                    {
                        "id": face_id,
                        "bbox": identity["sample_bbox"],
                        "frame_count": identity["frame_count"],
                        "first_seen_sec": round(identity["first_frame"] / fps, 2),
                        "last_seen_sec": round(identity["last_frame"] / fps, 2),
                        "thumbnail_file": thumb_name if thumbnail_url else "",
                        "thumbnail_url": thumbnail_url,
                    }
                )

            cache_file = Path(cache_path)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "file_id": file_id,
                "metadata": metadata,
                "faces": faces_payload,
                "frames": remapped_frames,
            }
            cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")

            if progress_cb:
                progress_cb(100, f"Scan complete. Found {len(faces_payload)} face(s).")

            return {
                "file_id": file_id,
                "media_type": "video",
                "metadata": metadata,
                "faces": faces_payload,
                "face_count": len(faces_payload),
            }
        finally:
            cap.release()

    def process_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        selected_ids=None,
        anonymize_all: bool = False,
        mode: str = "blur",
        options=None,
        cache_path: str | Path | None = None,
        max_duration_seconds: float | None = None,
        progress_cb=None,
    ) -> dict:
        metadata = self.probe_video(video_path, max_duration_seconds=max_duration_seconds)
        width = metadata["width"]
        height = metadata["height"]
        fps = metadata["fps"]
        expected_frames = metadata["frame_count"]

        ffmpeg_bin = resolve_ffmpeg_binary()

        cached_frames = None
        cached_faces = []
        if not anonymize_all and cache_path is not None and Path(cache_path).exists():
            try:
                cached_data = json.loads(Path(cache_path).read_text(encoding="utf-8"))
                cached_frames = cached_data.get("frames", {})
                cached_faces = cached_data.get("faces", [])
                if cached_data.get("metadata", {}).get("frame_count"):
                    expected_frames = cached_data["metadata"]["frame_count"]
            except Exception as exc:
                logger.warning(f"Failed to read cached tracks at {cache_path}: {exc}. Falling back to live detection.")
                cached_frames = None

        use_live_detection = anonymize_all or cached_frames is None
        detector = self._get_detector() if use_live_detection else None
        tracker = FaceTracker(use_reid=False, capture_thumbnails=False) if use_live_detection else None

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        ffmpeg_cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps}",
            "-i",
            "pipe:0",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            str(output_file),
        ]

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open video file for processing.")

        stderr_file = tempfile.TemporaryFile(mode="w+b")
        ffmpeg_proc = None
        selected_set = {int(v) for v in (selected_ids or [])}
        actual_frames = 0
        last_reported = -1

        try:
            if progress_cb:
                progress_cb(2, "Starting video anonymization...")

            ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

                if use_live_detection:
                    detections = detector.detect(frame, max_width=self.detection_max_width)
                    faces = tracker.update(frame, actual_frames, detections)
                    target_ids = [f.id for f in faces] if anonymize_all else selected_set
                else:
                    raw_entries = cached_frames.get(str(actual_frames), [])
                    faces = [Face(entry[0], tuple(entry[1:5])) for entry in raw_entries]
                    target_ids = selected_set

                processed_frame = _apply_filter(frame, faces, target_ids, mode=mode, options=options)

                try:
                    ffmpeg_proc.stdin.write(processed_frame.tobytes())
                except BrokenPipeError as exc:
                    raise RuntimeError("FFmpeg encoder stopped unexpectedly while writing frames.") from exc

                actual_frames += 1
                if progress_cb and expected_frames > 0:
                    pct = min(94, int((actual_frames / expected_frames) * 90) + 3)
                    if pct >= last_reported + 2:
                        last_reported = pct
                        progress_cb(pct, f"Rendering video ({actual_frames}/{expected_frames} frames)...")

            if ffmpeg_proc.stdin:
                ffmpeg_proc.stdin.close()

            if progress_cb:
                progress_cb(96, "Finalizing MP4 & audio muxing...")

            return_code = ffmpeg_proc.wait()
            stderr_file.seek(0)
            stderr_text = stderr_file.read().decode("utf-8", errors="replace").strip()

            if return_code != 0 or not output_file.exists() or output_file.stat().st_size == 0:
                output_file.unlink(missing_ok=True)
                detail = f": {stderr_text}" if stderr_text else ""
                raise RuntimeError(f"FFmpeg video encoding failed (exit {return_code}){detail}")

            metadata["frame_count"] = actual_frames
            metadata["duration_seconds"] = round(actual_frames / fps, 2)

            if progress_cb:
                progress_cb(100, "Video ready.")

            return {
                "output_file": output_file.name,
                "output_url": f"/output/{output_file.name}",
                "media_type": "video",
                "metadata": metadata,
                "faces": cached_faces,
                "face_count": len(cached_faces),
                "mode": mode,
                "anonymize_all": anonymize_all,
                "processed_ids": list(selected_set),
            }
        finally:
            cap.release()
            if ffmpeg_proc is not None:
                if ffmpeg_proc.stdin and not ffmpeg_proc.stdin.closed:
                    try:
                        ffmpeg_proc.stdin.close()
                    except OSError:
                        pass
                if ffmpeg_proc.poll() is None:
                    ffmpeg_proc.terminate()
                    try:
                        ffmpeg_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        ffmpeg_proc.kill()
            stderr_file.close()
