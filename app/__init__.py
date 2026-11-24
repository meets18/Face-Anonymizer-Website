import os
from pathlib import Path

from flask import Flask, jsonify, send_from_directory

from app.routes.jobs import jobs_bp
from app.routes.output import output_bp
from app.routes.process import process_bp
from app.routes.upload import upload_bp
from app.services.anonymizer_service import (
    DEFAULT_MAX_VIDEO_DURATION_SECONDS,
    STALE_OUTPUT_TTL_SECONDS,
    purge_stale_files,
    purge_stale_outputs,
    purge_stale_uploads,
)


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "runtime" / "uploads"
OUTPUT_DIR = BASE_DIR / "runtime" / "outputs"
THUMBNAIL_DIR = BASE_DIR / "runtime" / "thumbnails"
JOBS_DIR = BASE_DIR / "runtime" / "jobs"
LEGACY_UPLOAD_DIR = BASE_DIR / "uploads"
LEGACY_OUTPUT_DIR = BASE_DIR / "output"


def create_app():
    app = Flask(
        __name__,
        static_folder=str(BASE_DIR / "static"),
        static_url_path="/static",
    )

    max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "100"))
    max_video_duration = int(os.getenv("MAX_VIDEO_DURATION_SECONDS", str(DEFAULT_MAX_VIDEO_DURATION_SECONDS)))
    file_ttl_seconds = int(os.getenv("FILE_TTL_SECONDS", str(STALE_OUTPUT_TTL_SECONDS)))

    app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
    app.config["OUTPUT_FOLDER"] = str(OUTPUT_DIR)
    app.config["THUMBNAIL_FOLDER"] = str(THUMBNAIL_DIR)
    app.config["JOBS_FOLDER"] = str(JOBS_DIR)
    app.config["FILE_TTL_SECONDS"] = file_ttl_seconds
    app.config["OUTPUT_TTL_SECONDS"] = file_ttl_seconds
    app.config["MAX_UPLOAD_MB"] = max_upload_mb
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024
    app.config["MAX_VIDEO_DURATION_SECONDS"] = max_video_duration

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

    purge_stale_uploads(UPLOAD_DIR, ttl_seconds=file_ttl_seconds)
    purge_stale_outputs(OUTPUT_DIR, ttl_seconds=file_ttl_seconds)
    purge_stale_files(THUMBNAIL_DIR, ttl_seconds=file_ttl_seconds)
    purge_stale_files(JOBS_DIR, ttl_seconds=file_ttl_seconds)
    purge_stale_uploads(LEGACY_UPLOAD_DIR, ttl_seconds=0)
    purge_stale_outputs(LEGACY_OUTPUT_DIR, ttl_seconds=0)

    app.register_blueprint(upload_bp)
    app.register_blueprint(process_bp)
    app.register_blueprint(output_bp)
    app.register_blueprint(jobs_bp)

    @app.errorhandler(413)
    def handle_file_too_large(_error):
        limit_mb = app.config.get("MAX_UPLOAD_MB", 100)
        return jsonify({"error": f"File exceeds the {limit_mb} MB upload limit."}), 413

    @app.route("/")
    def index():
        return send_from_directory(app.static_folder, "face-anonymizer.html")

    return app
