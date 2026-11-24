import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4


class JobManager:
    """In-process background job manager with progress tracking and active-file protection."""

    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="video-job")
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._protected_by_job: dict[str, set[str]] = {}

    def submit_job(
        self,
        job_type: str,
        file_id: str,
        fn,
        protected_files: set[str] | list[str] | None = None,
        fn_kwargs: dict | None = None,
    ) -> dict:
        job_id = uuid4().hex
        now = time.time()
        protected = {Path(name).name for name in (protected_files or []) if name}
        if file_id:
            protected.add(Path(file_id).name)
        call_kwargs = dict(fn_kwargs or {})

        record = {
            "job_id": job_id,
            "job_type": job_type,
            "file_id": file_id,
            "status": "queued",
            "progress": 0,
            "message": "Queued for processing...",
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }

        with self._lock:
            self._jobs[job_id] = record
            self._protected_by_job[job_id] = protected
            snapshot = dict(record)

        def progress_cb(percent: int, message: str):
            clamped = max(0, min(100, int(percent)))
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["progress"] = clamped
                    job["message"] = message
                    job["updated_at"] = time.time()

        def runner():
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["status"] = "running"
                    job["progress"] = max(1, job["progress"])
                    job["message"] = "Starting..."
                    job["updated_at"] = time.time()

            try:
                result = fn(progress_cb=progress_cb, **call_kwargs)
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None:
                        job["status"] = "completed"
                        job["progress"] = 100
                        job["message"] = "Completed."
                        job["result"] = result
                        job["updated_at"] = time.time()
                        # Protect generated outputs and thumbnails while job is recent.
                        job_protected = self._protected_by_job.setdefault(job_id, set())
                        if isinstance(result, dict):
                            if result.get("output_file"):
                                job_protected.add(Path(result["output_file"]).name)
                            for face in result.get("faces", []):
                                if isinstance(face, dict) and face.get("thumbnail_file"):
                                    job_protected.add(Path(face["thumbnail_file"]).name)
            except Exception as exc:
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None:
                        job["status"] = "failed"
                        job["error"] = str(exc) or "Video processing failed."
                        job["message"] = job["error"]
                        job["updated_at"] = time.time()

        self._executor.submit(runner)
        return snapshot

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def get_protected_filenames(self, recent_window_seconds: int = 300) -> set[str]:
        now = time.time()
        protected: set[str] = set()
        with self._lock:
            for job_id, job in self._jobs.items():
                is_active = job["status"] in ("queued", "running")
                is_recent = (now - job["updated_at"]) <= recent_window_seconds
                if is_active or is_recent:
                    protected.update(self._protected_by_job.get(job_id, set()))
        return protected

    def prune_old_jobs(self, ttl_seconds: int = 1800):
        cutoff = time.time() - ttl_seconds
        with self._lock:
            stale_ids = [
                job_id
                for job_id, job in self._jobs.items()
                if job["status"] in ("completed", "failed") and job["updated_at"] < cutoff
            ]
            for job_id in stale_ids:
                self._jobs.pop(job_id, None)
                self._protected_by_job.pop(job_id, None)


job_manager = JobManager()
