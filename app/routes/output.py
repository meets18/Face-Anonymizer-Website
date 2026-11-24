from pathlib import Path

from flask import Blueprint, current_app, jsonify, send_from_directory

from app.services.anonymizer_service import (
    STALE_OUTPUT_TTL_SECONDS,
    purge_stale_files,
    purge_stale_outputs,
)


output_bp = Blueprint("output", __name__)


@output_bp.route("/output/<path:filename>", methods=["GET"])
def get_output_file(filename):
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename:
        return jsonify({"error": "Invalid output file reference"}), 400

    output_dir = Path(current_app.config["OUTPUT_FOLDER"])
    ttl = current_app.config.get("OUTPUT_TTL_SECONDS")
    if ttl is None:
        ttl = STALE_OUTPUT_TTL_SECONDS
    purge_stale_outputs(output_dir, ttl_seconds=ttl)
    target_path = output_dir / safe_name

    if not target_path.exists():
        return jsonify({"error": "Output file not found"}), 404

    response = send_from_directory(output_dir, safe_name, conditional=True)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0, private"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@output_bp.route("/thumbnails/<path:filename>", methods=["GET"])
def get_thumbnail_file(filename):
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename:
        return jsonify({"error": "Invalid thumbnail file reference"}), 400

    thumb_dir = Path(current_app.config["THUMBNAIL_FOLDER"])
    ttl = current_app.config.get("FILE_TTL_SECONDS", STALE_OUTPUT_TTL_SECONDS)
    purge_stale_files(thumb_dir, ttl_seconds=ttl)
    target_path = thumb_dir / safe_name

    if not target_path.exists():
        return jsonify({"error": "Thumbnail not found"}), 404

    response = send_from_directory(thumb_dir, safe_name)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0, private"
    return response
