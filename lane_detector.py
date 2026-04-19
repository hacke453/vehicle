"""
lane_detector.py — Lane Identification, Direction Classification,
                   Lane-Change Detection & Wrong-Way Alerting

Two lane-boundary strategies
─────────────────────────────
A) Equal vertical strips (default)
   Divides the frame width into LANE_COUNT equal columns.
   Works well when the camera is overhead or the road runs straight up-frame.

B) Polygon lanes  (set LANE_POLYGONS in config.py)
   Each lane is a quadrilateral given as 4 (x, y) pixel vertices.
   Required for perspective footage — uses cv2.pointPolygonTest internally.

Direction vocabulary
─────────────────────
  'up'   → vehicles travel upward   (decreasing y)  — "going" / outbound
  'down' → vehicles travel downward (increasing y)  — "back"  / inbound
  None   → undecided (not enough data yet)

Events emitted by LaneManager.update()
────────────────────────────────────────
  LaneChangeEvent  – a confirmed track moved from one lane to another
  WrongWayEvent    – a confirmed track is moving against its lane's direction
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import config


# ─────────────────────────────────────────────────────────────────────────────
# Event dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LaneChangeEvent:
    frame_idx:    int
    track_id:     int
    label:        str
    from_lane_id: int
    to_lane_id:   int

    def __str__(self):
        return (f"[LANE CHANGE] frame={self.frame_idx}  "
                f"#{self.track_id} ({self.label})  "
                f"L{self.from_lane_id + 1} -> L{self.to_lane_id + 1}")


@dataclass
class WrongWayEvent:
    frame_idx:      int
    track_id:       int
    label:          str
    lane_id:        int
    lane_direction: str
    vehicle_dir:    str

    def __str__(self):
        return (f"[WRONG WAY]   frame={self.frame_idx}  "
                f"#{self.track_id} ({self.label})  "
                f"lane={self.lane_id + 1} expects '{self.lane_direction}' "
                f"but vehicle going '{self.vehicle_dir}'")


# ─────────────────────────────────────────────────────────────────────────────
# Lane
# ─────────────────────────────────────────────────────────────────────────────

class Lane:
    """
    One traffic lane — either a vertical strip or a polygon region.
    """

    def __init__(self,
                 lane_id: int,
                 x_start: int,
                 x_end: int,
                 polygon: Optional[List[Tuple[int, int]]] = None,
                 forced_direction: Optional[str] = None):

        self.id      = lane_id
        self.x_start = x_start
        self.x_end   = x_end

        self._poly_pts: Optional[np.ndarray] = None
        if polygon:
            self._poly_pts = np.array(polygon, dtype=np.int32)

        self._votes: Dict[str, int] = {'up': 0, 'down': 0}
        self._forced_direction = forced_direction

        self.class_counts: Dict[str, Dict[str, int]] = {}
        self.total_up   = 0
        self.total_down = 0
        self.change_count = 0          # lane-change arrivals into this lane

        # Wrong-way streak per track_id
        self._ww_streak: Dict[int, int] = {}

        self.active_ids: set = set()

    # ── Containment ──────────────────────────────────────────────────────────

    def contains_point(self, cx: int, cy: int) -> bool:
        if self._poly_pts is not None:
            return cv2.pointPolygonTest(
                self._poly_pts, (float(cx), float(cy)), measureDist=False) >= 0
        return self.x_start <= cx < self.x_end

    # ── Direction inference ───────────────────────────────────────────────────

    def add_vote(self, direction: str):
        if direction in self._votes:
            self._votes[direction] += 1

    @property
    def direction(self) -> Optional[str]:
        if self._forced_direction:
            return self._forced_direction
        total = sum(self._votes.values())
        min_v = getattr(config, 'LANE_MIN_VOTES', 10)
        if total < min_v:
            return None
        up_pct = self._votes['up'] / total
        if up_pct >= 0.60:
            return 'up'
        if up_pct <= 0.40:
            return 'down'
        return None

    @property
    def direction_label(self) -> str:
        d = self.direction
        if d == 'up':
            return 'GOING  ^'
        if d == 'down':
            return 'BACK   v'
        return '???'

    # ── Wrong-way streak ──────────────────────────────────────────────────────

    def tick_wrong_way(self, track_id: int, is_wrong: bool) -> bool:
        """Increment streak; return True exactly when threshold is first crossed."""
        min_frames = getattr(config, 'WRONG_WAY_MIN_FRAMES', 8)
        if is_wrong:
            prev = self._ww_streak.get(track_id, 0)
            self._ww_streak[track_id] = prev + 1
            return self._ww_streak[track_id] == min_frames
        self._ww_streak.pop(track_id, None)
        return False

    def is_wrong_way_active(self, track_id: int) -> bool:
        min_frames = getattr(config, 'WRONG_WAY_MIN_FRAMES', 8)
        return self._ww_streak.get(track_id, 0) >= min_frames

    # ── Crossings ─────────────────────────────────────────────────────────────

    def add_crossing(self, direction: str, label: str):
        self.class_counts.setdefault(label, {'up': 0, 'down': 0})
        self.class_counts[label][direction] += 1
        if direction == 'up':
            self.total_up += 1
        else:
            self.total_down += 1

    # ── Geometry helpers ──────────────────────────────────────────────────────

    @property
    def center_x(self) -> int:
        if self._poly_pts is not None:
            return int(self._poly_pts[:, 0].mean())
        return (self.x_start + self.x_end) // 2

    @property
    def poly_pts(self) -> Optional[np.ndarray]:
        return self._poly_pts

    # ── Misc ──────────────────────────────────────────────────────────────────

    def reset_active(self):
        self.active_ids.clear()

    def vote_summary(self) -> str:
        return f"up={self._votes['up']} dn={self._votes['down']}"

    def reset(self):
        self._votes       = {'up': 0, 'down': 0}
        self.class_counts = {}
        self.total_up     = 0
        self.total_down   = 0
        self.change_count = 0
        self.active_ids.clear()
        self._ww_streak.clear()

    def __repr__(self):
        return f"Lane(id={self.id}, dir={self.direction}, {self.vote_summary()})"


# ─────────────────────────────────────────────────────────────────────────────
# Lane Manager
# ─────────────────────────────────────────────────────────────────────────────

class LaneManager:
    """
    Manages all lanes; emits LaneChangeEvent and WrongWayEvent objects.

    Instantiate once (after frame dimensions are known), then call
    update(active_tracks, frame_idx) every frame.
    """

    def __init__(self, frame_width: int, frame_height: int = 0):
        overrides: Dict[int, str] = getattr(config, 'LANE_DIRECTION_OVERRIDE', {})
        polys: list               = getattr(config, 'LANE_POLYGONS', [])

        self.lanes: List[Lane] = []

        if polys:
            for i, poly in enumerate(polys):
                xs = [p[0] for p in poly]
                self.lanes.append(Lane(
                    lane_id=i,
                    x_start=min(xs),
                    x_end=max(xs),
                    polygon=poly,
                    forced_direction=overrides.get(i)))
        else:
            n      = getattr(config, 'LANE_COUNT', 2)
            lane_w = frame_width // n
            for i in range(n):
                x0 = i * lane_w
                x1 = (i + 1) * lane_w if i < n - 1 else frame_width
                self.lanes.append(Lane(
                    lane_id=i,
                    x_start=x0,
                    x_end=x1,
                    forced_direction=overrides.get(i)))

        # Crossing deduplication
        self._counted_up_ids:   set = set()
        self._counted_down_ids: set = set()

        # Lane-change tracking: track_id → last confirmed lane_id
        self._prev_lane: Dict[int, int] = {}

        # Feature flags
        self._do_lane_change = getattr(config, 'LANE_CHANGE_DETECTION', True)
        self._do_wrong_way   = getattr(config, 'WRONG_WAY_DETECTION',   True)

    # ── Main update ──────────────────────────────────────────────────────────

    def update(self,
               active_tracks,
               frame_idx: int = 0
               ) -> Tuple[List[LaneChangeEvent], List[WrongWayEvent]]:
        """
        Assign every confirmed VehicleTrack to a lane; accumulate votes;
        detect lane changes and wrong-way driving.

        Returns
        -------
        (lane_change_events, wrong_way_events)
        """
        lane_changes: List[LaneChangeEvent] = []
        wrong_ways:   List[WrongWayEvent]   = []

        for lane in self.lanes:
            lane.reset_active()

        for track in active_tracks:
            cx, cy = track.get_center()
            lane   = self._lane_for_point(cx, cy)

            if lane is None:
                track.lane_id = -1
                continue

            track.lane_id = lane.id
            lane.active_ids.add(track.id)

            # ── Direction vote ────────────────────────────────────────
            direction = track.estimate_direction()
            if direction:
                lane.add_vote(direction)

            # ── Crossing deduplication ────────────────────────────────
            if track.counted_up and track.id not in self._counted_up_ids:
                self._counted_up_ids.add(track.id)
                lane.add_crossing('up', track.label)

            if track.counted_down and track.id not in self._counted_down_ids:
                self._counted_down_ids.add(track.id)
                lane.add_crossing('down', track.label)

            # ── Lane-change detection ─────────────────────────────────
            if self._do_lane_change:
                prev = self._prev_lane.get(track.id)
                if prev is not None and prev != lane.id:
                    ev = LaneChangeEvent(
                        frame_idx=frame_idx,
                        track_id=track.id,
                        label=track.label,
                        from_lane_id=prev,
                        to_lane_id=lane.id)
                    lane_changes.append(ev)
                    lane.change_count += 1
                self._prev_lane[track.id] = lane.id

            # ── Wrong-way detection ───────────────────────────────────
            if self._do_wrong_way and direction and lane.direction:
                is_wrong = (direction != lane.direction)
                fired    = lane.tick_wrong_way(track.id, is_wrong)
                if fired:
                    ev = WrongWayEvent(
                        frame_idx=frame_idx,
                        track_id=track.id,
                        label=track.label,
                        lane_id=lane.id,
                        lane_direction=lane.direction,
                        vehicle_dir=direction)
                    wrong_ways.append(ev)
                # Expose flag on track so visualiser can render alert
                track.wrong_way = lane.is_wrong_way_active(track.id)

        # Purge stale prev-lane entries for gone tracks
        active_set = {t.id for t in active_tracks}
        for tid in [k for k in self._prev_lane if k not in active_set]:
            del self._prev_lane[tid]

        return lane_changes, wrong_ways

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _lane_for_point(self, cx: int, cy: int) -> Optional[Lane]:
        for lane in self.lanes:
            if lane.contains_point(cx, cy):
                return lane
        return None

    def get_lane(self, lane_id: int) -> Optional[Lane]:
        return self.lanes[lane_id] if 0 <= lane_id < len(self.lanes) else None

    def summary(self) -> Dict:
        return {
            lane.id: {
                'direction':    lane.direction,
                'total_up':     lane.total_up,
                'total_down':   lane.total_down,
                'votes':        dict(lane._votes),
                'active':       len(lane.active_ids),
                'lane_changes': lane.change_count,
            }
            for lane in self.lanes
        }

    def reset(self):
        for lane in self.lanes:
            lane.reset()
        self._counted_up_ids.clear()
        self._counted_down_ids.clear()
        self._prev_lane.clear()
