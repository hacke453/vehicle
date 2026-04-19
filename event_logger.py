"""
event_logger.py — CSV Event Logger

Writes a timestamped CSV record for every:
  • vehicle crossing   (line crossed, direction, lane, class, speed)
  • speeding alert     (first frame speed exceeded the limit)
  • lane-change event
  • wrong-way event

CSV columns
───────────
  timestamp   – wall-clock time (ISO-8601)
  frame       – video frame index
  event_type  – 'CROSSING' | 'SPEEDING' | 'LANE_CHANGE' | 'WRONG_WAY'
  track_id    – vehicle track ID
  label       – vehicle class (Car, Truck, …)
  lane_id     – 1-based lane number
  direction   – 'up' | 'down' | ''
  speed_kmh   – estimated speed at event time (0 if estimation disabled)
  detail      – human-readable extra info
"""

from __future__ import annotations

import csv
import os
import datetime
from typing import List

import config
from lane_detector import LaneChangeEvent, WrongWayEvent


class EventLogger:
    """
    Open once, call log_*() methods each frame, close at end.

    logger = EventLogger()

    # Per-frame:
    logger.log_crossings(active_tracks, frame_idx)
    logger.log_speeding(active_tracks, frame_idx)
    logger.log_lane_events(lane_changes, wrong_ways, frame_idx)

    # At shutdown:
    logger.close()
    """

    COLUMNS = [
        'timestamp', 'frame', 'event_type',
        'track_id', 'label', 'lane_id', 'direction', 'speed_kmh', 'detail'
    ]

    def __init__(self):
        self._enabled    = getattr(config, 'LOG_EVENTS', True)
        self._fh         = None
        self._writer     = None
        self._seen_up:   set = set()
        self._seen_down: set = set()
        self._seen_speed: set = set()   # track IDs already logged for speeding

        if not self._enabled:
            return

        log_path = getattr(config, 'LOG_FILE', './output/events.csv')
        os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)

        self._fh     = open(log_path, 'w', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._fh, fieldnames=self.COLUMNS)
        self._writer.writeheader()
        self._fh.flush()
        print(f"[EventLogger] Writing events to: {log_path}")

    # ── Crossing logger ───────────────────────────────────────────────────────

    def log_crossings(self, active_tracks, frame_idx: int):
        """Record a CROSSING row the first time each track crosses a line."""
        if not self._enabled:
            return
        for t in active_tracks:
            spd = round(getattr(t, 'speed_kmh', 0.0), 1)
            if t.counted_up and t.id not in self._seen_up:
                self._seen_up.add(t.id)
                self._write(frame_idx, 'CROSSING', t.id, t.label,
                            t.lane_id, 'up', spd,
                            f"crossed UP line in lane {t.lane_id + 1}")
            if t.counted_down and t.id not in self._seen_down:
                self._seen_down.add(t.id)
                self._write(frame_idx, 'CROSSING', t.id, t.label,
                            t.lane_id, 'down', spd,
                            f"crossed DOWN line in lane {t.lane_id + 1}")

    # ── Speeding logger ───────────────────────────────────────────────────────

    def log_speeding(self, active_tracks, frame_idx: int):
        """Record a SPEEDING row the first time a track exceeds the speed limit."""
        if not self._enabled:
            return
        if not getattr(config, 'SPEED_ESTIMATION', False):
            return
        limit = getattr(config, 'SPEED_LIMIT_KMPH', 60)
        for t in active_tracks:
            if getattr(t, 'speeding', False) and t.id not in self._seen_speed:
                self._seen_speed.add(t.id)
                spd = round(getattr(t, 'speed_kmh', 0.0), 1)
                self._write(frame_idx, 'SPEEDING', t.id, t.label,
                            t.lane_id, t.direction or '', spd,
                            f"{spd} km/h exceeds limit of {limit} km/h "
                            f"in lane {t.lane_id + 1}")

    # ── Lane event logger ─────────────────────────────────────────────────────

    def log_lane_events(self,
                        lane_changes: List[LaneChangeEvent],
                        wrong_ways:   List[WrongWayEvent],
                        frame_idx:    int):
        if not self._enabled:
            return
        for ev in lane_changes:
            self._write(frame_idx, 'LANE_CHANGE',
                        ev.track_id, ev.label, ev.to_lane_id, '', 0,
                        f"L{ev.from_lane_id + 1} -> L{ev.to_lane_id + 1}")
        for ev in wrong_ways:
            self._write(frame_idx, 'WRONG_WAY',
                        ev.track_id, ev.label, ev.lane_id, ev.vehicle_dir, 0,
                        f"lane expects '{ev.lane_direction}' "
                        f"but vehicle going '{ev.vehicle_dir}'")

    # ── Internal write ────────────────────────────────────────────────────────

    def _write(self, frame_idx, event_type, track_id,
               label, lane_id, direction, speed_kmh, detail):
        if not self._writer:
            return
        self._writer.writerow({
            'timestamp':  datetime.datetime.now().isoformat(timespec='milliseconds'),
            'frame':      frame_idx,
            'event_type': event_type,
            'track_id':   track_id,
            'label':      label,
            'lane_id':    lane_id + 1 if isinstance(lane_id, int) and lane_id >= 0 else lane_id,
            'direction':  direction,
            'speed_kmh':  speed_kmh,
            'detail':     detail,
        })
        self._fh.flush()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def close(self):
        if self._fh:
            self._fh.close()
            self._fh     = None
            self._writer = None

    def reset(self):
        self._seen_up.clear()
        self._seen_down.clear()
        self._seen_speed.clear()

    def __del__(self):
        self.close()
