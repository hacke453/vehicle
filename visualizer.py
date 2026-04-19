"""
visualizer.py — Drawing & Visualization Utilities

Handles all cv2 drawing operations so main.py stays clean.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import config
from vehicle_tracker import VehicleTrack


class Visualizer:
    """Draws bounding boxes, labels, counting lines, and statistics on frames."""

    # ── Lane overlays ─────────────────────────────────────────────────────────

    @staticmethod
    def draw_lanes(frame: np.ndarray, lanes) -> np.ndarray:
        """
        Draw lane boundaries (strip lines or polygons), tinted fills,
        direction banners, and per-lane count badges.
        """
        h, w = frame.shape[:2]

        for lane in lanes:
            cx        = lane.center_x
            direction = lane.direction

            # ── Colour theme ──────────────────────────────────────────
            if direction == 'up':
                lane_color = (255, 80,  255)   # Magenta  — going/outbound
                text_color = (255, 80,  255)
                bg_color   = (80,  0,   80)
            elif direction == 'down':
                lane_color = (0,   220, 220)   # Cyan     — back/inbound
                text_color = (0,   220, 220)
                bg_color   = (0,   60,  60)
            else:
                lane_color = (120, 120, 120)   # Grey     — undecided
                text_color = (160, 160, 160)
                bg_color   = (30,  30,  30)

            # ── Tinted fill ───────────────────────────────────────────
            overlay = frame.copy()
            alpha   = 0.07 if direction else 0.04
            if lane.poly_pts is not None:
                cv2.fillPoly(overlay, [lane.poly_pts], bg_color)
            else:
                cv2.rectangle(overlay,
                              (lane.x_start, 0), (lane.x_end, h),
                              bg_color, -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            # ── Boundary line ─────────────────────────────────────────
            if lane.poly_pts is not None:
                cv2.polylines(frame, [lane.poly_pts],
                              isClosed=True, color=lane_color,
                              thickness=1, lineType=cv2.LINE_AA)
            elif lane.x_end < w:
                cv2.line(frame, (lane.x_end, 0), (lane.x_end, h),
                         lane_color, 1, cv2.LINE_AA)

            # ── Header banner ─────────────────────────────────────────
            banner_h = 48
            bx, by   = lane.x_start if lane.poly_pts is None else (cx - 55), 0
            bw       = (lane.x_end - lane.x_start) if lane.poly_pts is None else 110

            ban_overlay = frame.copy()
            cv2.rectangle(ban_overlay, (bx, by), (bx + bw, by + banner_h),
                          bg_color, -1)
            cv2.addWeighted(ban_overlay, 0.65, frame, 0.35, 0, frame)

            cv2.putText(frame, f"Lane {lane.id + 1}",
                        (cx - 28, 16), config.FONT, 0.50, text_color, 1, cv2.LINE_AA)

            dir_txt = lane.direction_label
            (tw, _), _ = cv2.getTextSize(dir_txt, config.FONT, 0.48, 1)
            cv2.putText(frame, dir_txt,
                        (cx - tw // 2, 36), config.FONT, 0.48, text_color, 1, cv2.LINE_AA)

            # ── Bottom count badge ────────────────────────────────────
            summary = f"^{lane.total_up}  v{lane.total_down}"
            (sw, _), _ = cv2.getTextSize(summary, config.FONT, 0.42, 1)
            sy = h - 8
            cv2.rectangle(frame,
                          (cx - sw // 2 - 4, sy - 14), (cx + sw // 2 + 4, sy + 2),
                          bg_color, -1)
            cv2.putText(frame, summary,
                        (cx - sw // 2, sy), config.FONT, 0.42, text_color, 1, cv2.LINE_AA)

            # ── Lane-change badge (top-right of banner) ───────────────
            if lane.change_count > 0:
                badge_txt = f"LC:{lane.change_count}"
                (bw2, _), _ = cv2.getTextSize(badge_txt, config.FONT, 0.35, 1)
                bx2 = cx + 30
                cv2.rectangle(frame, (bx2 - 2, 38), (bx2 + bw2 + 2, 48),
                               (60, 60, 0), -1)
                cv2.putText(frame, badge_txt,
                            (bx2, 47), config.FONT, 0.35, (0, 220, 220), 1, cv2.LINE_AA)

        return frame

    # ── Counting Lines ────────────────────────────────────────────────────────

    @staticmethod
    def draw_counting_lines(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        # UP line — Magenta
        cv2.line(frame, (0, config.COUNT_LINE_UP), (w, config.COUNT_LINE_UP),
                 (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "UP", (5, config.COUNT_LINE_UP - 6),
                    config.FONT, 0.5, (255, 0, 255), 1, cv2.LINE_AA)
        # DOWN line — Cyan
        cv2.line(frame, (0, config.COUNT_LINE_DOWN), (w, config.COUNT_LINE_DOWN),
                 (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, "DOWN", (5, config.COUNT_LINE_DOWN - 6),
                    config.FONT, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        # Detection zone boundaries — dashed grey
        Visualizer._draw_dashed_line(frame, config.UP_LIMIT, (180, 180, 180))
        Visualizer._draw_dashed_line(frame, config.DOWN_LIMIT, (180, 180, 180))
        return frame

    @staticmethod
    def _draw_dashed_line(frame, y: int, color, dash=20, gap=10):
        w = frame.shape[1]
        x = 0
        while x < w:
            cv2.line(frame, (x, y), (min(x + dash, w), y), color, 1, cv2.LINE_AA)
            x += dash + gap

    # ── Attention ROI box ─────────────────────────────────────────────────────

    @staticmethod
    def draw_attention_roi(frame: np.ndarray,
                           roi_bbox: Optional[Tuple]) -> np.ndarray:
        if roi_bbox is None:
            return frame
        x, y, w, h = roi_bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 1,
                       cv2.LINE_AA)
        cv2.putText(frame, "Attention ROI", (x, y - 5),
                    config.FONT, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        return frame

    # ── Vehicle tracks ────────────────────────────────────────────────────────

    @staticmethod
    def draw_tracks(frame: np.ndarray,
                    tracks: List[VehicleTrack]) -> np.ndarray:
        for t in tracks:
            x, y, w, h = t.bbox
            label       = t.label
            color       = config.CLASS_COLORS.get(label, config.CLASS_COLORS["Vehicle"])
            wrong_way   = getattr(t, 'wrong_way', False)
            box_color   = (0, 0, 220) if wrong_way else color
            thickness   = 3 if wrong_way else 2

            # Bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, thickness, cv2.LINE_AA)

            # Label pill
            label_text = ("!! " if wrong_way else "") + label
            if config.SHOW_CONFIDENCE and t.confidence > 0:
                label_text += f" {t.confidence:.0%}"
            speeding = getattr(t, 'speeding', False)
            if getattr(config, 'SPEED_ESTIMATION', False) and t.speed_kmh > 1.0:
                speed_str   = f" {t.speed_kmh:.0f}km/h"
                label_text += speed_str
                if speeding:
                    box_color = (0, 80, 255)   # orange — speeding
            (tw, th), _ = cv2.getTextSize(label_text, config.FONT, 0.55, 1)
            cv2.rectangle(frame, (x, y - th - 8), (x + tw + 6, y), box_color, -1)
            cv2.putText(frame, label_text, (x + 3, y - 4),
                        config.FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

            # Track ID + Lane
            cx, cy = t.get_center()
            cv2.circle(frame, (cx, cy), 3, box_color, -1)
            lane_tag = f"#{t.id}" if t.lane_id < 0 else f"#{t.id} L{t.lane_id + 1}"
            cv2.putText(frame, lane_tag, (cx + 5, cy - 5),
                        config.FONT, 0.35, (220, 220, 220), 1, cv2.LINE_AA)

            # Direction arrow
            if t.direction == 'up':
                cv2.arrowedLine(frame, (cx, cy + 15), (cx, cy - 15),
                                box_color, 2, tipLength=0.4)
            elif t.direction == 'down':
                cv2.arrowedLine(frame, (cx, cy - 15), (cx, cy + 15),
                                box_color, 2, tipLength=0.4)

            # Wrong-way banner below the box
            if wrong_way:
                ww_txt = "WRONG WAY"
                (ww_w, ww_h), _ = cv2.getTextSize(ww_txt, config.FONT, 0.55, 2)
                wx = max(0, cx - ww_w // 2)
                wy = y + h + ww_h + 6
                cv2.rectangle(frame, (wx - 3, wy - ww_h - 2),
                              (wx + ww_w + 3, wy + 2), (0, 0, 150), -1)
                cv2.putText(frame, ww_txt, (wx, wy),
                            config.FONT, 0.55, (0, 60, 255), 2, cv2.LINE_AA)

        return frame

    # ── HUD / Stats overlay ───────────────────────────────────────────────────

    @staticmethod
    def draw_hud(frame: np.ndarray,
                 counts: Dict,
                 fps: float,
                 mode: str = "YOLO",
                 lanes=None) -> np.ndarray:
        h, w = frame.shape[:2]

        # Semi-transparent panel background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (230, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        y = 22
        cv2.putText(frame, "VEHICLE SYSTEM", (8, y),
                    config.FONT, 0.52, (0, 200, 255), 1, cv2.LINE_AA)
        y += 20
        cv2.putText(frame, f"Mode: {mode}", (8, y),
                    config.FONT, 0.38, (180, 180, 180), 1, cv2.LINE_AA)

        if config.SHOW_FPS:
            y += 20
            fps_color = (0, 255, 0) if fps >= 20 else (0, 140, 255) if fps >= 10 else (0, 0, 255)
            cv2.putText(frame, f"FPS: {fps:.1f}", (8, y),
                        config.FONT, 0.45, fps_color, 1, cv2.LINE_AA)

        y += 8
        cv2.line(frame, (5, y), (225, y), (80, 80, 80), 1)
        y += 14
        cv2.putText(frame, f"UP   (^): {counts['total_up']}", (8, y),
                    config.FONT, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
        y += 18
        cv2.putText(frame, f"DOWN (v): {counts['total_down']}", (8, y),
                    config.FONT, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

        if counts.get('by_class'):
            y += 10
            cv2.line(frame, (5, y), (225, y), (80, 80, 80), 1)
            y += 14
            cv2.putText(frame, "By Class:", (8, y),
                        config.FONT, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
            for label, dirs in counts['by_class'].items():
                color = config.CLASS_COLORS.get(label, (200, 200, 200))
                y += 16
                cv2.putText(frame, f"  {label[:4]}: ^{dirs['up']} v{dirs['down']}",
                            (8, y), config.FONT, 0.38, color, 1, cv2.LINE_AA)

        # ── Per-lane section ──────────────────────────────────────────
        if lanes:
            y += 10
            cv2.line(frame, (5, y), (225, y), (80, 80, 80), 1)
            y += 14
            cv2.putText(frame, "Lanes:", (8, y),
                        config.FONT, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
            for lane in lanes:
                direction = lane.direction
                if direction == 'up':
                    lc = (255, 80, 255)
                elif direction == 'down':
                    lc = (0, 220, 220)
                else:
                    lc = (130, 130, 130)

                y += 16
                n_active = len(lane.active_ids)
                dir_sym  = "^" if direction == 'up' else ("v" if direction == 'down' else "?")
                cv2.putText(frame,
                            f"  L{lane.id + 1} [{dir_sym}] "
                            f"^{lane.total_up} v{lane.total_down} "
                            f"({n_active})",
                            (8, y), config.FONT, 0.36, lc, 1, cv2.LINE_AA)

                if lane.change_count > 0:
                    y += 13
                    cv2.putText(frame, f"     LC:{lane.change_count}",
                                (8, y), config.FONT, 0.33,
                                (0, 200, 200), 1, cv2.LINE_AA)

        return frame

    # ── Mask overlay (debug) ──────────────────────────────────────────────────

    @staticmethod
    def overlay_mask(frame: np.ndarray,
                     mask: np.ndarray,
                     alpha: float = 0.35) -> np.ndarray:
        """Blend the attention debug mask onto the frame."""
        if mask is None or mask.shape[:2] != frame.shape[:2]:
            return frame
        if len(mask.shape) == 2:
            mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(frame, 1.0 - alpha, mask, alpha, 0)
