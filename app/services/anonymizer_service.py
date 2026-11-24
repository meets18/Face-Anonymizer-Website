import time
from pathlib import Path
from uuid import uuid4

import cv2
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from app.services.job_manager import job_manager
from core.pipeline.processor import Processor
from core.pipeline.video_processor import VideoProcessor


ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS

STALE_UPLOAD_TTL_SECONDS = 60 * 30
STALE_OUTPUT_TTL_SECONDS = 60 * 30
DEFAULT_MAX_VIDEO_DURATION_SECONDS = 120

processor = Processor()
video_processor = VideoProcessor(detector=processor.detector)


def get_media_type(filename: str) -> str:
    extension = Path(filename or "").suffix.lower()
    if extension in ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    if extension in ALLOWED_VIDEO_EXTENSIONS:
        return "video"
    raise ValueError("Unsupported file type.")


def is_video_file(filename: str) -> bool:
    return Path(filename or "").suffix.lower() in ALLOWED_VIDEO_EXTENSIONS


def _resolve_upload_path(
    file_id: str,
    upload_dir: str | Path,
    allowed_extensions: set[str] = ALLOWED_EXTENSIONS,
) -> Path:
    filename = Path(file_id or "").name
    if not filename or filename != file_id:
        raise ValueError("Invalid file reference.")

    extension = Path(filename).suffix.lower()
    if extension not in allowed_extensions:
        raise ValueError("Unsupported file type.")

    upload_root = Path(upload_dir).resolve()
    path = (upload_root / filename).resolve()

    if path.parent != upload_root:
        raise ValueError("Invalid file reference.")

    if not path.exists() or not path.is_file():
        raise FileNotFoundError("Uploaded file was not found.")

    return path


def _build_output_path(
    output_dir: str | Path,
    source_path: Path,
    extension_override: str | None = None,
) -> Path:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    suffix = extension_override if extension_override is not None else source_path.suffix
    return output_root / f"output_{source_path.stem}_{uuid4().hex[:8]}{suffix}"


def _build_analysis_cache_path(jobs_dir: str | Path, file_id: str) -> Path:
    jobs_root = Path(jobs_dir)
    jobs_root.mkdir(parents=True, exist_ok=True)
    return jobs_root / f"analysis_{Path(file_id).stem}.json"


def _face_payload(faces):
    return [face.to_dict() for face in faces]


def _delete_file(path: Path | None):
    if not path:
        return

    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def purge_stale_files(
    directory: str | Path,
    ttl_seconds: int,
    protected_names: set[str] | None = None,
):
    root = Path(directory)
    if not root.exists():
        return

    protected = set(protected_names or set())
    protected.update(job_manager.get_protected_filenames())

    cutoff = time.time() - ttl_seconds
    for path in root.iterdir():
        if not path.is_file():
            continue
        if path.name in protected:
            continue
        try:
            if ttl_seconds <= 0 or path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except OSError:
            continue


def purge_stale_uploads(upload_dir: str | Path, ttl_seconds: int = STALE_UPLOAD_TTL_SECONDS):
    purge_stale_files(upload_dir, ttl_seconds)


def purge_stale_outputs(output_dir: str | Path, ttl_seconds: int = STALE_OUTPUT_TTL_SECONDS):
    purge_stale_files(output_dir, ttl_seconds)


def save_uploaded_file(
    file: FileStorage,
    upload_dir: str | Path,
    max_video_duration_seconds: float = DEFAULT_MAX_VIDEO_DURATION_SECONDS,
    ttl_seconds: int = STALE_UPLOAD_TTL_SECONDS,
) -> dict:
    filename = secure_filename(file.filename or "")
    if not filename:
        raise ValueError("Filename is missing.")

    media_type = get_media_type(filename)
    extension = Path(filename).suffix.lower()

    upload_root = Path(upload_dir)
    upload_root.mkdir(parents=True, exist_ok=True)
    purge_stale_uploads(upload_root, ttl_seconds=ttl_seconds)
    job_manager.prune_old_jobs(ttl_seconds=ttl_seconds)

    saved_path = upload_root / f"{uuid4().hex}{extension}"
    file.save(saved_path)

    metadata = None
    if media_type == "video":
        try:
            metadata = video_processor.probe_video(
                saved_path,
                max_duration_seconds=max_video_duration_seconds,
            )
        except Exception:
            _delete_file(saved_path)
            raise

    return {
        "path": saved_path,
        "file_id": saved_path.name,
        "media_type": media_type,
        "metadata": metadata,
    }


def analyze_image(file_id: str, upload_dir: str | Path):
    source_path = _resolve_upload_path(file_id, upload_dir, allowed_extensions=ALLOWED_IMAGE_EXTENSIONS)
    faces = processor.detect_faces(str(source_path))

    return {
        "file_id": source_path.name,
        "media_type": "image",
        "faces": _face_payload(faces),
        "face_count": len(faces),
    }


def process_image(
    file_id: str,
    allowed_ids=None,
    mode="blur",
    options=None,
    upload_dir="uploads",
    output_dir="output",
    ttl_seconds: int = STALE_OUTPUT_TTL_SECONDS,
):
    source_path = _resolve_upload_path(file_id, upload_dir, allowed_extensions=ALLOWED_IMAGE_EXTENSIONS)
    selected_ids = [int(v) for v in (allowed_ids or [])]
    process_options = dict(options or {})

    mask_image_id = process_options.get("mask_image_id") or process_options.get("mask_image_path")
    if mask_image_id:
        overlay_path = _resolve_upload_path(
            mask_image_id,
            upload_dir,
            allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        )
        process_options["mask_image_path"] = str(overlay_path)
    else:
        process_options.pop("mask_image_path", None)

    purge_stale_uploads(upload_dir, ttl_seconds=ttl_seconds)
    purge_stale_outputs(output_dir, ttl_seconds=ttl_seconds)

    output_image, faces = processor.process_image(
        str(source_path),
        selected_ids,
        mode=mode,
        options=process_options,
    )

    if output_image is None:
        raise ValueError("Processor could not read the input image.")

    output_path = _build_output_path(output_dir, source_path)
    success = cv2.imwrite(str(output_path), output_image)
    if not success:
        raise RuntimeError("Failed to save processed image.")

    return {
        "file_id": source_path.name,
        "media_type": "image",
        "output_file": output_path.name,
        "faces": _face_payload(faces),
        "face_count": len(faces),
        "mode": mode,
        "options": process_options,
        "processed_ids": selected_ids,
    }


def start_video_analysis_job(
    file_id: str,
    upload_dir: str | Path,
    thumbnail_dir: str | Path,
    jobs_dir: str | Path,
    max_video_duration_seconds: float = DEFAULT_MAX_VIDEO_DURATION_SECONDS,
    ttl_seconds: int = STALE_UPLOAD_TTL_SECONDS,
) -> dict:
    source_path = _resolve_upload_path(file_id, upload_dir, allowed_extensions=ALLOWED_VIDEO_EXTENSIONS)
    cache_path = _build_analysis_cache_path(jobs_dir, source_path.name)

    purge_stale_files(upload_dir, ttl_seconds, protected_names={source_path.name})
    purge_stale_files(thumbnail_dir, ttl_seconds)
    purge_stale_files(jobs_dir, ttl_seconds, protected_names={cache_path.name})

    return job_manager.submit_job(
        job_type="analyze_video",
        file_id=source_path.name,
        fn=video_processor.analyze_video,
        protected_files={source_path.name, cache_path.name},
        fn_kwargs={
            "video_path": source_path,
            "file_id": source_path.name,
            "thumbnail_dir": thumbnail_dir,
            "cache_path": cache_path,
            "max_duration_seconds": max_video_duration_seconds,
        },
    )


def start_video_process_job(
    file_id: str,
    anonymize_ids=None,
    anonymize_all: bool = False,
    mode: str = "blur",
    options=None,
    upload_dir: str | Path = "uploads",
    output_dir: str | Path = "output",
    jobs_dir: str | Path = "jobs",
    max_video_duration_seconds: float = DEFAULT_MAX_VIDEO_DURATION_SECONDS,
    ttl_seconds: int = STALE_OUTPUT_TTL_SECONDS,
) -> dict:
    source_path = _resolve_upload_path(file_id, upload_dir, allowed_extensions=ALLOWED_VIDEO_EXTENSIONS)
    selected_ids = [int(v) for v in (anonymize_ids or [])]
    process_options = dict(options or {})
    protected = {source_path.name}

    mask_image_id = process_options.get("mask_image_id") or process_options.get("mask_image_path")
    if mask_image_id:
        overlay_path = _resolve_upload_path(
            mask_image_id,
            upload_dir,
            allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        )
        process_options["mask_image_path"] = str(overlay_path)
        protected.add(overlay_path.name)
    else:
        process_options.pop("mask_image_path", None)

    output_path = _build_output_path(output_dir, source_path, extension_override=".mp4")
    cache_path = _build_analysis_cache_path(jobs_dir, source_path.name)
    protected.add(output_path.name)
    protected.add(cache_path.name)

    purge_stale_files(upload_dir, ttl_seconds, protected_names=protected)
    purge_stale_files(output_dir, ttl_seconds, protected_names=protected)
    purge_stale_files(jobs_dir, ttl_seconds, protected_names=protected)

    return job_manager.submit_job(
        job_type="process_video",
        file_id=source_path.name,
        fn=video_processor.process_video,
        protected_files=protected,
        fn_kwargs={
            "video_path": source_path,
            "output_path": output_path,
            "selected_ids": selected_ids,
            "anonymize_all": anonymize_all,
            "mode": mode,
            "options": process_options,
            "cache_path": cache_path if cache_path.exists() else None,
            "max_duration_seconds": max_video_duration_seconds,
        },
    )
