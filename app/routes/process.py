from flask import Blueprint, current_app, jsonify, request

from app.services.anonymizer_service import (
    analyze_image,
    is_video_file,
    process_image,
    start_video_analysis_job,
    start_video_process_job,
)

process_bp = Blueprint("process", __name__)


@process_bp.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    file_id = data.get("file_id") or data.get("filepath")

    if not file_id:
        return jsonify({"error": "file_id is required"}), 400

    try:
        if is_video_file(file_id):
            job = start_video_analysis_job(
                file_id=file_id,
                upload_dir=current_app.config["UPLOAD_FOLDER"],
                thumbnail_dir=current_app.config["THUMBNAIL_FOLDER"],
                jobs_dir=current_app.config["JOBS_FOLDER"],
                max_video_duration_seconds=current_app.config["MAX_VIDEO_DURATION_SECONDS"],
                ttl_seconds=current_app.config["FILE_TTL_SECONDS"],
            )
            return jsonify(
                {
                    "job_id": job["job_id"],
                    "file_id": job["file_id"],
                    "media_type": "video",
                    "status": job["status"],
                    "progress": job["progress"],
                    "message": job["message"],
                }
            ), 202

        result = analyze_image(file_id, current_app.config["UPLOAD_FOLDER"])
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result), 200


@process_bp.route("/process", methods=["POST"])
def process():
    data = request.get_json(silent=True) or {}

    file_id = data.get("file_id") or data.get("filepath")
    if not file_id:
        return jsonify({"error": "file_id is required"}), 400

    if "anonymize_ids" in data:
        target_ids = data.get("anonymize_ids", [])
    else:
        target_ids = data.get("allowed_ids", [])

    anonymize_all = bool(data.get("anonymize_all", False))
    mode = data.get("mode", "blur")
    options = data.get("options", {})

    if not isinstance(target_ids, list):
        return jsonify({"error": "anonymize_ids must be a list"}), 400
    if not isinstance(options, dict):
        return jsonify({"error": "options must be an object"}), 400

    try:
        if is_video_file(file_id):
            job = start_video_process_job(
                file_id=file_id,
                anonymize_ids=target_ids,
                anonymize_all=anonymize_all,
                mode=mode,
                options=options,
                upload_dir=current_app.config["UPLOAD_FOLDER"],
                output_dir=current_app.config["OUTPUT_FOLDER"],
                jobs_dir=current_app.config["JOBS_FOLDER"],
                max_video_duration_seconds=current_app.config["MAX_VIDEO_DURATION_SECONDS"],
                ttl_seconds=current_app.config["FILE_TTL_SECONDS"],
            )
            return jsonify(
                {
                    "job_id": job["job_id"],
                    "file_id": job["file_id"],
                    "media_type": "video",
                    "status": job["status"],
                    "progress": job["progress"],
                    "message": job["message"],
                }
            ), 202

        result = process_image(
            file_id=file_id,
            allowed_ids=target_ids,
            mode=mode,
            options=options,
            upload_dir=current_app.config["UPLOAD_FOLDER"],
            output_dir=current_app.config["OUTPUT_FOLDER"],
            ttl_seconds=current_app.config["FILE_TTL_SECONDS"],
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "output": result["output_file"],
            "output_file": result["output_file"],
            "output_url": f"/output/{result['output_file']}",
            "media_type": "image",
            "faces": result["faces"],
            "face_count": result["face_count"],
            "mode": result["mode"],
            "processed_ids": result["processed_ids"],
        }
    ), 200
