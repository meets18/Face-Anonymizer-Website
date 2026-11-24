from flask import Blueprint, current_app, jsonify, request

from app.services.anonymizer_service import save_uploaded_file


upload_bp = Blueprint("upload", __name__)


@upload_bp.route("/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "No file selected"}), 400

    try:
        saved = save_uploaded_file(
            file,
            current_app.config["UPLOAD_FOLDER"],
            max_video_duration_seconds=current_app.config["MAX_VIDEO_DURATION_SECONDS"],
            ttl_seconds=current_app.config["FILE_TTL_SECONDS"],
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    file_id = saved["file_id"]
    payload = {
        "file_id": file_id,
        "filepath": file_id,
        "filename": file_id,
        "media_type": saved["media_type"],
    }
    if saved.get("metadata") is not None:
        payload["metadata"] = saved["metadata"]

    return jsonify(payload), 201
