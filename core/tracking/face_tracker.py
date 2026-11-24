import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.models.face import Face
from core.tracking.face_embedder import FaceEmbedder


@dataclass
class _Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    first_frame: int
    last_frame: int
    velocity: tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    missed: int = 0
    embedding_sum: np.ndarray | None = None
    embedding_count: int = 0
    best_score: float = 0.0
    best_crop: np.ndarray | None = None
    best_frame: int = 0
    best_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    active: bool = True
    seen_frames: set[int] = field(default_factory=set)

    @property
    def mean_embedding(self) -> np.ndarray | None:
        if self.embedding_sum is None or self.embedding_count == 0:
            return None
        vec = self.embedding_sum / float(self.embedding_count)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            return None
        return vec / norm

    def add_embedding(self, embedding: np.ndarray | None):
        if embedding is None:
            return
        if self.embedding_sum is None:
            self.embedding_sum = embedding.astype(np.float32).copy()
        else:
            self.embedding_sum = self.embedding_sum + embedding.astype(np.float32)
        self.embedding_count += 1


class FaceTracker:
    """IoU/motion face tracker with EMA smoothing, short occlusion hold, and optional SFace re-ID."""

    def __init__(
        self,
        use_reid: bool = True,
        embedder: FaceEmbedder | None = None,
        iou_threshold: float = 0.25,
        max_center_dist_ratio: float = 0.9,
        max_missed_frames: int = 10,
        ema_alpha: float = 0.65,
        reid_threshold: float = 0.363,
        embed_interval: int = 15,
        min_face_size_for_embed: int = 36,
        capture_thumbnails: bool = True,
    ):
        self.use_reid = use_reid
        self.embedder = embedder if embedder is not None else (FaceEmbedder() if use_reid else None)
        self.iou_threshold = iou_threshold
        self.max_center_dist_ratio = max_center_dist_ratio
        self.max_missed_frames = max_missed_frames
        self.ema_alpha = ema_alpha
        self.reid_threshold = reid_threshold
        self.embed_interval = embed_interval
        self.min_face_size_for_embed = min_face_size_for_embed
        self.capture_thumbnails = capture_thumbnails

        self._next_id = 0
        self._tracks: dict[int, _Track] = {}

    @staticmethod
    def _iou(box_a, box_b) -> float:
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        inter_left = max(ax, bx)
        inter_top = max(ay, by)
        inter_right = min(ax + aw, bx + bw)
        inter_bottom = min(ay + ah, by + bh)

        inter_w = max(0.0, inter_right - inter_left)
        inter_h = max(0.0, inter_bottom - inter_top)
        inter_area = inter_w * inter_h
        if inter_area <= 0.0:
            return 0.0

        union = (aw * ah) + (bw * bh) - inter_area
        return inter_area / union if union > 0.0 else 0.0

    @staticmethod
    def _center_dist_ratio(box_a, box_b) -> float:
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        acx, acy = ax + aw * 0.5, ay + ah * 0.5
        bcx, bcy = bx + bw * 0.5, by + bh * 0.5
        dist = math.hypot(acx - bcx, acy - bcy)
        ref_size = max(1.0, 0.5 * (max(aw, ah) + max(bw, bh)))
        return dist / ref_size

    @staticmethod
    def _clip_int_bbox(bbox, width: int, height: int) -> tuple[int, int, int, int] | None:
        x = max(0, int(round(bbox[0])))
        y = max(0, int(round(bbox[1])))
        x2 = min(width, int(round(bbox[0] + bbox[2])))
        y2 = min(height, int(round(bbox[1] + bbox[3])))
        w = x2 - x
        h = y2 - y
        if w <= 0 or h <= 0:
            return None
        return (x, y, w, h)

    @staticmethod
    def _extract_thumbnail_crop(frame, bbox, target_size: int = 160) -> np.ndarray | None:
        frame_h, frame_w = frame.shape[:2]
        x, y, w, h = [int(v) for v in bbox]
        if w <= 0 or h <= 0:
            return None

        # Create a nicely framed square crop with generous head margin.
        side = int(round(max(w, h) * 1.45))
        cx = x + w // 2
        cy = y + h // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(frame_w, x1 + side)
        y2 = min(frame_h, y1 + side)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)

    def _maybe_update_thumbnail(self, track: _Track, frame, frame_idx: int, bbox, confidence: float):
        if not self.capture_thumbnails or frame is None:
            return
        w, h = bbox[2], bbox[3]
        score = float(w * h) * max(0.1, float(confidence))
        if track.best_crop is None or score > track.best_score:
            crop = self._extract_thumbnail_crop(frame, bbox)
            if crop is not None:
                track.best_score = score
                track.best_crop = crop
                track.best_frame = frame_idx
                track.best_bbox = tuple(int(v) for v in bbox)

    def _try_extract_embedding(self, frame, bbox) -> np.ndarray | None:
        if not self.use_reid or self.embedder is None or not self.embedder.is_available:
            return None
        if min(bbox[2], bbox[3]) < self.min_face_size_for_embed:
            return None
        return self.embedder.extract(frame, bbox)

    def _match_inactive_by_reid(self, embedding: np.ndarray | None, excluded_ids: set[int]) -> int | None:
        if embedding is None:
            return None
        best_id = None
        best_sim = self.reid_threshold
        for track_id, track in self._tracks.items():
            if track_id in excluded_ids or track.active:
                continue
            sim = FaceEmbedder.similarity(embedding, track.mean_embedding)
            if sim >= best_sim:
                best_sim = sim
                best_id = track_id
        return best_id

    def update(self, frame, frame_idx: int, detections: list[Face]) -> list[Face]:
        frame_h, frame_w = frame.shape[:2]

        # 1. Predict active tracks forward with damped velocity
        active_ids = [tid for tid, t in self._tracks.items() if t.active]
        predicted_boxes: dict[int, tuple[float, float, float, float]] = {}
        for tid in active_ids:
            track = self._tracks[tid]
            px = track.bbox[0] + track.velocity[0] * 0.5
            py = track.bbox[1] + track.velocity[1] * 0.5
            predicted_boxes[tid] = (px, py, track.bbox[2], track.bbox[3])

        # 2. Compute pairwise match scores between active tracks and detections
        candidate_pairs: list[tuple[float, int, int]] = []
        for tid in active_ids:
            pbox = predicted_boxes[tid]
            for det_idx, det in enumerate(detections):
                iou = self._iou(pbox, det.bbox)
                dist_ratio = self._center_dist_ratio(pbox, det.bbox)
                if iou >= self.iou_threshold or dist_ratio <= self.max_center_dist_ratio:
                    score = iou + max(0.0, 1.0 - dist_ratio) * 0.5
                    candidate_pairs.append((score, tid, det_idx))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _, tid, det_idx in candidate_pairs:
            if tid in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(det_idx)

            track = self._tracks[tid]
            det = detections[det_idx]
            dx, dy, dw, dh = [float(v) for v in det.bbox]
            ox, oy, ow, oh = track.bbox
            alpha = self.ema_alpha

            new_x = alpha * dx + (1.0 - alpha) * ox
            new_y = alpha * dy + (1.0 - alpha) * oy
            new_w = alpha * dw + (1.0 - alpha) * ow
            new_h = alpha * dh + (1.0 - alpha) * oh

            vx = new_x - ox
            vy = new_y - oy
            track.velocity = (0.5 * vx + 0.5 * track.velocity[0], 0.5 * vy + 0.5 * track.velocity[1])
            track.bbox = (new_x, new_y, new_w, new_h)
            track.last_frame = frame_idx
            track.hits += 1
            track.missed = 0
            track.active = True
            track.seen_frames.add(frame_idx)

            self._maybe_update_thumbnail(track, frame, frame_idx, det.bbox, det.confidence)
            if track.hits % self.embed_interval == 0:
                track.add_embedding(self._try_extract_embedding(frame, det.bbox))

        # 3. Handle unmatched detections (re-ID against inactive tracks or create new)
        frame_used_ids = set(matched_tracks)
        for det_idx, det in enumerate(detections):
            if det_idx in matched_dets:
                continue

            embedding = self._try_extract_embedding(frame, det.bbox)
            reid_match = self._match_inactive_by_reid(embedding, frame_used_ids)

            if reid_match is not None:
                track = self._tracks[reid_match]
                track.bbox = tuple(float(v) for v in det.bbox)
                track.velocity = (0.0, 0.0)
                track.last_frame = frame_idx
                track.hits += 1
                track.missed = 0
                track.active = True
                track.seen_frames.add(frame_idx)
                track.add_embedding(embedding)
                self._maybe_update_thumbnail(track, frame, frame_idx, det.bbox, det.confidence)
                frame_used_ids.add(reid_match)
            else:
                new_id = self._next_id
                self._next_id += 1
                track = _Track(
                    track_id=new_id,
                    bbox=tuple(float(v) for v in det.bbox),
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    seen_frames={frame_idx},
                )
                track.add_embedding(embedding)
                self._maybe_update_thumbnail(track, frame, frame_idx, det.bbox, det.confidence)
                self._tracks[new_id] = track
                frame_used_ids.add(new_id)

        # 4. Advance unmatched active tracks (short occlusion hold)
        output_faces: list[Face] = []
        for tid in list(active_ids):
            if tid in matched_tracks:
                continue
            track = self._tracks[tid]
            track.missed += 1
            if track.missed > self.max_missed_frames:
                track.active = False
            else:
                track.bbox = predicted_boxes[tid]
                track.velocity = (track.velocity[0] * 0.7, track.velocity[1] * 0.7)
                track.seen_frames.add(frame_idx)
                frame_used_ids.add(tid)

        # 5. Build emitted Face objects for current frame
        for tid in sorted(frame_used_ids):
            track = self._tracks[tid]
            clipped = self._clip_int_bbox(track.bbox, frame_w, frame_h)
            if clipped is not None:
                output_faces.append(Face(tid, clipped, confidence=1.0))

        return output_faces

    def consolidate_identities(self, frame_records: dict[int, list[list[int]]]):
        """Merge non-co-occurring tracks that share strong SFace similarity, remapping IDs to 0..K-1."""
        track_ids = sorted(self._tracks.keys())
        parent = {tid: tid for tid in track_ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                root, child = (ra, rb) if ra < rb else (rb, ra)
                parent[child] = root

        if self.use_reid and len(track_ids) > 1:
            embeddings = {tid: self._tracks[tid].mean_embedding for tid in track_ids}
            for i, tid_a in enumerate(track_ids):
                emb_a = embeddings[tid_a]
                if emb_a is None:
                    continue
                frames_a = self._tracks[tid_a].seen_frames
                for tid_b in track_ids[i + 1 :]:
                    emb_b = embeddings[tid_b]
                    if emb_b is None:
                        continue
                    # Never merge two tracks that appeared in the exact same frame.
                    if not frames_a.isdisjoint(self._tracks[tid_b].seen_frames):
                        continue
                    sim = FaceEmbedder.similarity(emb_a, emb_b)
                    if sim >= self.reid_threshold:
                        union(tid_a, tid_b)

        # Group tracks by merged root and assign sequential canonical IDs 0..K-1
        groups: dict[int, list[_Track]] = {}
        for tid in track_ids:
            root = find(tid)
            groups.setdefault(root, []).append(self._tracks[tid])

        # Sort identities by first appearance frame, then by total frames descending
        ordered_groups = sorted(
            groups.values(),
            key=lambda g: (min(t.first_frame for t in g), -sum(len(t.seen_frames) for t in g)),
        )

        old_to_new: dict[int, int] = {}
        identities: list[dict] = []
        for new_id, group in enumerate(ordered_groups):
            for t in group:
                old_to_new[t.track_id] = new_id

            best_track = max(group, key=lambda t: t.best_score)
            all_frames = set()
            for t in group:
                all_frames.update(t.seen_frames)

            identities.append(
                {
                    "id": new_id,
                    "first_frame": min(t.first_frame for t in group),
                    "last_frame": max(t.last_frame for t in group),
                    "frame_count": len(all_frames),
                    "best_crop": best_track.best_crop,
                    "sample_bbox": list(best_track.best_bbox),
                }
            )

        remapped_frames: dict[str, list[list[int]]] = {}
        for frame_idx, entries in frame_records.items():
            remapped = []
            seen_in_frame = set()
            for old_id, x, y, w, h in entries:
                mapped_id = old_to_new.get(old_id, old_id)
                if mapped_id in seen_in_frame:
                    continue
                seen_in_frame.add(mapped_id)
                remapped.append([mapped_id, x, y, w, h])
            if remapped:
                remapped_frames[str(frame_idx)] = remapped

        return remapped_frames, identities
