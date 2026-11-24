import io
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import create_app
from core.models.face import Face
from core.pipeline.video_processor import VideoProcessor, resolve_ffmpeg_binary
from core.tracking.face_embedder import FaceEmbedder
from core.tracking.face_tracker import FaceTracker


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = PROJECT_ROOT / "static" / "img.jpg"


def _create_test_video(
    output_path: Path,
    width: int = 320,
    height: int = 240,
    fps: int = 10,
    num_frames: int = 15,
    with_audio: bool = True,
    embed_face_photo: bool = False,
):
    ffmpeg_bin = resolve_ffmpeg_binary()
    duration = num_frames / float(fps)

    cmd = [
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
        str(fps),
        "-i",
        "pipe:0",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration:.2f}"])
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"])

    cmd.extend(
        [
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2" if (width % 2 == 0 and height % 2 == 0) else "null",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-shortest",
            str(output_path),
        ]
    )

    if width % 2 != 0 or height % 2 != 0:
        # Use mpeg4 for odd-dimension synthetic input so we can test FFmpeg even-scaling on output.
        cmd = [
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
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "mpeg4",
            str(output_path),
        ]

    face_patch = None
    if embed_face_photo and SAMPLE_IMAGE.exists():
        img = cv2.imread(str(SAMPLE_IMAGE))
        if img is not None:
            patch_h = min(height - 20, 180)
            patch_w = min(width - 20, int(round(img.shape[1] * (patch_h / img.shape[0]))))
            face_patch = cv2.resize(img, (patch_w, patch_h), interpolation=cv2.INTER_AREA)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(num_frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        if face_patch is not None:
            ph, pw = face_patch.shape[:2]
            x = min(width - pw, 10 + i * 2)
            y = max(0, (height - ph) // 2)
            frame[y : y + ph, x : x + pw] = face_patch
        else:
            cv2.circle(frame, (60 + i * 4, height // 2), 30, (200, 180, 160), -1)
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    _, stderr = proc.communicate()
    assert proc.returncode == 0, f"Failed to synthesize video: {stderr.decode(errors='replace')}"


def _has_audio_stream(video_path: Path) -> bool:
    ffmpeg_bin = resolve_ffmpeg_binary()
    res = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "Audio:" in res.stderr


def _has_h264_video_stream(video_path: Path) -> bool:
    ffmpeg_bin = resolve_ffmpeg_binary()
    res = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "Video: h264" in res.stderr


class _StubEmbedder:
    is_available = True

    def __init__(self, vector_fn):
        self._vector_fn = vector_fn

    def extract(self, frame, bbox):
        return self._vector_fn(frame, bbox)


def test_face_embedder_fallback_when_disabled(tmp_path):
    embedder = FaceEmbedder(model_path=tmp_path / "missing.onnx", auto_download=False)
    assert embedder.is_available is False
    dummy = np.zeros((120, 120, 3), dtype=np.uint8)
    assert embedder.extract(dummy, (10, 10, 50, 50)) is None


def test_face_tracker_smoothing_and_occlusion_hold():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    tracker = FaceTracker(use_reid=False, max_missed_frames=3, capture_thumbnails=False)

    f0 = tracker.update(frame, 0, [Face(0, (50, 50, 60, 60))])
    f1 = tracker.update(frame, 1, [Face(0, (56, 52, 60, 60))])
    # Occluded for 2 frames — tracker should hold same ID
    f2 = tracker.update(frame, 2, [])
    f3 = tracker.update(frame, 3, [])
    # Reappears nearby — should keep same ID
    f4 = tracker.update(frame, 4, [Face(0, (66, 54, 60, 60))])

    assert [f.id for f in f0] == [0]
    assert [f.id for f in f1] == [0]
    assert [f.id for f in f2] == [0]
    assert [f.id for f in f3] == [0]
    assert [f.id for f in f4] == [0]


def test_face_tracker_reid_merges_across_cut_without_merging_cooccurring():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    emb_person_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_person_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    def fake_vector(_frame, bbox):
        # Left side = Person A, right side = Person B, center after cut = Person A
        x = bbox[0]
        return emb_person_b if x > 200 else emb_person_a

    tracker = FaceTracker(
        use_reid=True,
        embedder=_StubEmbedder(fake_vector),
        max_missed_frames=1,
        reid_threshold=0.5,
        capture_thumbnails=True,
    )

    records = {}
    # Frames 0..2: Person A (left) and Person B (right) appear together
    for i in range(3):
        tracked = tracker.update(frame, i, [Face(0, (20, 40, 60, 60)), Face(1, (220, 40, 60, 60))])
        records[i] = [[f.id, *f.bbox] for f in tracked]

    # Cut: 4 empty frames so active tracks go inactive
    for i in range(3, 7):
        tracker.update(frame, i, [])

    # Frames 7..9: Person A reappears in center
    for i in range(7, 10):
        tracked = tracker.update(frame, i, [Face(0, (120, 60, 60, 60))])
        records[i] = [[f.id, *f.bbox] for f in tracked]

    remapped, identities = tracker.consolidate_identities(records)
    assert len(identities) == 2
    # Person A should appear in both frames 0 and 9 with the exact same canonical ID
    frame0_ids = {entry[0] for entry in remapped["0"]}
    frame9_ids = {entry[0] for entry in remapped["9"]}
    assert len(frame0_ids) == 2
    assert frame9_ids.issubset(frame0_ids)


def test_video_processor_probe_and_duration_limit(tmp_path):
    vid = tmp_path / "clip.mp4"
    _create_test_video(vid, width=320, height=240, fps=10, num_frames=20, with_audio=True)

    meta = VideoProcessor.probe_video(vid, max_duration_seconds=10)
    assert meta["width"] == 320
    assert meta["height"] == 240
    assert meta["duration_seconds"] >= 1.5

    with pytest.raises(ValueError, match="exceeds the maximum allowed"):
        VideoProcessor.probe_video(vid, max_duration_seconds=1.0)


def test_video_processor_preserves_audio_and_handles_odd_silent(tmp_path):
    from app.services.anonymizer_service import video_processor as vp

    # 1. Video with audio
    src_audio = tmp_path / "with_audio.mp4"
    out_audio = tmp_path / "out_audio.mp4"
    _create_test_video(src_audio, width=320, height=240, fps=10, num_frames=12, with_audio=True, embed_face_photo=True)

    res = vp.process_video(src_audio, out_audio, anonymize_all=True, mode="blur")
    assert out_audio.exists() and out_audio.stat().st_size > 0
    assert res["media_type"] == "video"
    assert _has_h264_video_stream(out_audio)
    assert _has_audio_stream(out_audio)

    # 2. Silent video with odd dimensions (321x241)
    src_odd = tmp_path / "odd_silent.mp4"
    out_odd = tmp_path / "out_odd.mp4"
    _create_test_video(src_odd, width=321, height=241, fps=10, num_frames=8, with_audio=False)

    vp.process_video(src_odd, out_odd, anonymize_all=True, mode="pixelate")
    assert out_odd.exists() and out_odd.stat().st_size > 0
    assert _has_h264_video_stream(out_odd)


def _poll_until_done(client, job_id: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.get_json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.15)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


@pytest.fixture
def flask_client(tmp_path):
    app = create_app()
    app.config["TESTING"] = True
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["OUTPUT_FOLDER"] = str(tmp_path / "outputs")
    app.config["THUMBNAIL_FOLDER"] = str(tmp_path / "thumbnails")
    app.config["JOBS_FOLDER"] = str(tmp_path / "jobs")
    app.config["MAX_VIDEO_DURATION_SECONDS"] = 30
    for key in ("UPLOAD_FOLDER", "OUTPUT_FOLDER", "THUMBNAIL_FOLDER", "JOBS_FOLDER"):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)
    return app.test_client()


def test_flask_video_selective_and_quick_workflows(flask_client, tmp_path):
    sample_vid = tmp_path / "sample.mp4"
    _create_test_video(sample_vid, width=320, height=240, fps=10, num_frames=10, with_audio=True, embed_face_photo=True)

    # Upload video
    with sample_vid.open("rb") as fh:
        up_resp = flask_client.post(
            "/upload",
            data={"file": (io.BytesIO(fh.read()), "sample.mp4")},
            content_type="multipart/form-data",
        )
    assert up_resp.status_code == 201
    up_data = up_resp.get_json()
    assert up_data["media_type"] == "video"
    file_id = up_data["file_id"]

    # Analyze video (async 202)
    an_resp = flask_client.post("/analyze", json={"file_id": file_id})
    assert an_resp.status_code == 202
    an_job = _poll_until_done(flask_client, an_resp.get_json()["job_id"])
    assert an_job["status"] == "completed", an_job.get("error")
    an_result = an_job["result"]
    assert an_result["media_type"] == "video"

    # If faces were detected, verify thumbnail endpoint serves them
    face_ids = [f["id"] for f in an_result["faces"]]
    if an_result["faces"] and an_result["faces"][0].get("thumbnail_url"):
        thumb_resp = flask_client.get(an_result["faces"][0]["thumbnail_url"])
        assert thumb_resp.status_code == 200

    # Selective process video (uses cached tracks)
    pr_resp = flask_client.post(
        "/process",
        json={"file_id": file_id, "anonymize_ids": face_ids, "anonymize_all": False, "mode": "blur"},
    )
    assert pr_resp.status_code == 202
    pr_job = _poll_until_done(flask_client, pr_resp.get_json()["job_id"])
    assert pr_job["status"] == "completed", pr_job.get("error")
    out_url = pr_job["result"]["output_url"]

    # Verify HTTP Range 206 support for browser <video> playback
    range_resp = flask_client.get(out_url, headers={"Range": "bytes=0-1023"})
    assert range_resp.status_code == 206
    assert len(range_resp.data) <= 1024

    # Quick anonymize-all video workflow
    quick_resp = flask_client.post(
        "/process",
        json={"file_id": file_id, "anonymize_all": True, "mode": "mask", "options": {"mask_style": "black_box"}},
    )
    assert quick_resp.status_code == 202
    quick_job = _poll_until_done(flask_client, quick_resp.get_json()["job_id"])
    assert quick_job["status"] == "completed", quick_job.get("error")
    assert flask_client.get(quick_job["result"]["output_url"]).status_code == 200


def test_flask_image_regression_and_validation(flask_client):
    # Unsupported extension
    bad_resp = flask_client.post(
        "/upload",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400

    # Unknown job ID
    assert flask_client.get("/jobs/nonexistent").status_code == 404

    if not SAMPLE_IMAGE.exists():
        pytest.skip("static/img.jpg not found")

    up_resp = flask_client.post(
        "/upload",
        data={"file": (io.BytesIO(SAMPLE_IMAGE.read_bytes()), "img.jpg")},
        content_type="multipart/form-data",
    )
    assert up_resp.status_code == 201
    up_data = up_resp.get_json()
    assert up_data["media_type"] == "image"
    file_id = up_data["file_id"]

    an_resp = flask_client.post("/analyze", json={"file_id": file_id})
    assert an_resp.status_code == 200
    faces = an_resp.get_json()["faces"]
    ids = [f["id"] for f in faces]

    pr_resp = flask_client.post("/process", json={"file_id": file_id, "anonymize_ids": ids, "mode": "blur"})
    assert pr_resp.status_code == 200
    out_url = pr_resp.get_json()["output_url"]
    assert flask_client.get(out_url).status_code == 200
