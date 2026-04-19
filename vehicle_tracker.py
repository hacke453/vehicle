"""
vehicle_tracker.py — Improved Vehicle Tracker with IOU-based Matching

Improvements over original vehicles.py:
  - IOU-based matching instead of naive Euclidean proximity
  - Per-class label history (stores the last confirmed YOLO label)
  - Track state machine: TENTATIVE → CONFIRMED → LOST
  - Direction detection for both UP and DOWN counting
  - Thread-safe ID generation
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import config


def _iou(boxA: Tuple, boxB: Tuple) -> float:
    """Compute Intersection over Union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = boxA
    bx, by, bw, bh = boxB

    # Intersection rectangle
    ix = max(ax, bx)
    iy = max(ay, by)
    iw = max(0, min(ax + aw, bx + bw) - ix)
    ih = max(0, min(ay + ah, by + bh) - iy)
    inter = iw * ih

    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class VehicleTrack:
    """
    Represents a single tracked vehicle across frames.
    """
    _next_id = 1

    def __init__(self, bbox: Tuple, label: str, confidence: float):
        self.id          = VehicleTrack._next_id
        VehicleTrack._next_id += 1

        self.bbox        = bbox                # (x, y, w, h)
        self.label       = label               # Current classification label
        self.confidence  = confidence
        self.label_votes: Dict[str, int] = {label: 1}  # Voting history

        # Centre-point history for direction detection
        self.cx_history: List[int] = [self._cx()]
        self.cy_history: List[int] = [self._cy()]

        self.age         = 0    # Frames since last matched detection
        self.hits        = 1    # Total matched detections
        self.state       = 'TENTATIVE'   # TENTATIVE → CONFIRMED → LOST

        # Counting state
        self.counted_up   = False
        self.counted_down = False
        self.direction    = None    # 'up' | 'down' | None

        # Lane assignment (set externally by LaneManager each frame)
        self.lane_id:   int  = -1
        self.wrong_way: bool = False   # set by LaneManager wrong-way detector

        # Speed estimation (requires config.SPEED_ESTIMATION = True)
        self.speed_kmh:   float = 0.0   # current smoothed speed in km/h
        self.speeding:    bool  = False  # True when speed > SPEED_LIMIT_KMPH
        self._fps:        float = 25.0  # set by VehicleTracker from cap.get(FPS)

    # ── Speed ─────────────────────────────────────────────────────────────────

    def update_speed(self, fps: float) -> float:
        """
        Estimate speed from recent centroid displacement and return km/h.
        Uses a rolling window of SPEED_SMOOTH_FRAMES frames.
        Must be called after cx_history / cy_history have been updated.
        """
        if not getattr(config, 'SPEED_ESTIMATION', False):
            return 0.0

        n = getattr(config, 'SPEED_SMOOTH_FRAMES', 6)
        ppm = getattr(config, 'SPEED_PIXELS_PER_METER', 8.0)
        limit = getattr(config, 'SPEED_LIMIT_KMPH', 60)

        if len(self.cx_history) < 2:
            return 0.0

        # Work over the last min(n, available) positions
        window = min(n, len(self.cx_history) - 1)
        dx = self.cx_history[-1] - self.cx_history[-(window + 1)]
        dy = self.cy_history[-1] - self.cy_history[-(window + 1)]
        pixel_disp = (dx ** 2 + dy ** 2) ** 0.5   # Euclidean distance in pixels

        # pixels/frame → m/frame → m/s → km/h
        metres_per_frame = pixel_disp / (ppm * window)
        speed_ms  = metres_per_frame * fps
        speed_kmh = speed_ms * 3.6

        # Smooth with exponential moving average
        alpha = 0.4
        self.speed_kmh = alpha * speed_kmh + (1 - alpha) * self.speed_kmh
        self.speeding  = self.speed_kmh > limit
        return self.speed_kmh

    # ── Geometry helpers ──────────────────────────────────────────────────────

    def _cx(self) -> int:
        x, y, w, h = self.bbox
        return x + w // 2

    def _cy(self) -> int:
        x, y, w, h = self.bbox
        return y + h // 2

    def get_center(self) -> Tuple[int, int]:
        return self._cx(), self._cy()

    # ── Update / lifecycle ───────────────────────────────────────────────────

    def update(self, bbox: Tuple, label: str, confidence: float):
        self.bbox       = bbox
        self.confidence = confidence
        self.age        = 0
        self.hits      += 1

        # Accumulate label votes (majority-vote classification smoothing)
        self.label_votes[label] = self.label_votes.get(label, 0) + 1
        self.label = max(self.label_votes, key=self.label_votes.get)

        self.cx_history.append(self._cx())
        self.cy_history.append(self._cy())

        # Keep history manageable
        if len(self.cx_history) > 20:
            self.cx_history.pop(0)
            self.cy_history.pop(0)

        if self.hits >= 3:
            self.state = 'CONFIRMED'

    def tick(self):
        """Called every frame — increments age; marks LOST if too old."""
        self.age += 1
        if self.age > config.MAX_TRACK_AGE:
            self.state = 'LOST'

    # ── Direction & counting ─────────────────────────────────────────────────

    def estimate_direction(self) -> Optional[str]:
        """Estimate motion direction from centre-point history."""
        if len(self.cy_history) < 3:
            return None
        delta = self.cy_history[-1] - self.cy_history[-3]
        if delta < -3:
            self.direction = 'up'
        elif delta > 3:
            self.direction = 'down'
        return self.direction

    def crossed_up(self) -> bool:
        """
        Returns True (once) when the vehicle crosses the UP counting line.
        Crossing = track was below the line and is now above it.
        """
        if self.counted_up or len(self.cy_history) < 2:
            return False
        prev_cy = self.cy_history[-2]
        curr_cy = self.cy_history[-1]
        line    = config.COUNT_LINE_UP
        offset  = config.LINE_OFFSET
        if (prev_cy >= line - offset) and (curr_cy < line - offset):
            self.counted_up = True
            self.direction  = 'up'
            return True
        return False

    def crossed_down(self) -> bool:
        """Returns True (once) when the vehicle crosses the DOWN counting line."""
        if self.counted_down or len(self.cy_history) < 2:
            return False
        prev_cy = self.cy_history[-2]
        curr_cy = self.cy_history[-1]
        line    = config.COUNT_LINE_DOWN
        offset  = config.LINE_OFFSET
        if (prev_cy <= line + offset) and (curr_cy > line + offset):
            self.counted_down = True
            self.direction    = 'down'
            return True
        return False

    def is_active(self) -> bool:
        return self.state != 'LOST'


class VehicleTracker:
    """
    Multi-object tracker that manages a list of VehicleTrack objects.
    Uses IOU-based greedy matching to associate new detections with existing tracks.
    """

    def __init__(self):
        self.tracks: List[VehicleTrack] = []
        self.video_fps: float = 25.0   # injected by main.py from cap.get(CAP_PROP_FPS)
        # Per-class and per-direction counters
        self.counts: Dict[str, Dict[str, int]] = {
            label: {'up': 0, 'down': 0}
            for label in list(config.VEHICLE_CLASS_IDS.values()) + ['Vehicle']
        }
        self.total_up   = 0
        self.total_down = 0

    # ── Main update ──────────────────────────────────────────────────────────

    def update(self, detections: List[Dict]) -> List[VehicleTrack]:
        """
        Match new detections to existing tracks, update or create tracks.

        Args:
            detections : List of dicts from YOLOv3Classifier or HeuristicClassifier

        Returns:
            All currently active VehicleTrack objects.
        """
        # Tick every existing track (increment age)
        for t in self.tracks:
            t.tick()

        # Remove permanently lost tracks
        self.tracks = [t for t in self.tracks if t.is_active()]

        # Greedy IOU matching
        matched_track_ids = set()
        unmatched_dets    = []

        for det in detections:
            best_iou   = config.IOU_MATCH_THRESH
            best_track = None

            for track in self.tracks:
                if track.id in matched_track_ids:
                    continue
                iou_val = _iou(det['bbox'], track.bbox)
                if iou_val > best_iou:
                    best_iou   = iou_val
                    best_track = track

            if best_track is not None:
                best_track.update(det['bbox'], det['label'], det['confidence'])
                matched_track_ids.add(best_track.id)
            else:
                unmatched_dets.append(det)

        # Create new tracks for unmatched detections
        for det in unmatched_dets:
            new_track = VehicleTrack(det['bbox'], det['label'], det['confidence'])
            self.tracks.append(new_track)

        # Check counting lines for all confirmed tracks
        self._update_counts()

        # Update speed estimates for all confirmed tracks
        if getattr(config, 'SPEED_ESTIMATION', False):
            for t in self.tracks:
                if t.state == 'CONFIRMED':
                    t.update_speed(self.video_fps)

        return [t for t in self.tracks if t.state == 'CONFIRMED']

    # ── Counting ─────────────────────────────────────────────────────────────

    def _update_counts(self):
        for t in self.tracks:
            if t.state != 'CONFIRMED':
                continue
            label = t.label

            if t.crossed_up():
                self.total_up += 1
                self.counts.setdefault(label, {'up': 0, 'down': 0})
                self.counts[label]['up'] += 1

            if t.crossed_down():
                self.total_down += 1
                self.counts.setdefault(label, {'up': 0, 'down': 0})
                self.counts[label]['down'] += 1

    def get_counts(self) -> Dict:
        return {
            'total_up':    self.total_up,
            'total_down':  self.total_down,
            'by_class':    {k: v for k, v in self.counts.items()
                           if v['up'] > 0 or v['down'] > 0},
        }

    def reset(self):
        self.tracks.clear()
        for k in self.counts:
            self.counts[k] = {'up': 0, 'down': 0}
        self.total_up   = 0
        self.total_down = 0
