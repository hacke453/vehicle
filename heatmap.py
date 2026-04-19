"""
heatmap.py — Vehicle Occupancy Heatmap

Accumulates the centroid positions of every confirmed VehicleTrack across
the entire session into a floating-point density map, then renders it as
a colour-coded heatmap PNG at session end.

The heatmap tells you:
  • Which lanes / zones carry the most traffic
  • Where vehicles cluster (congestion points)
  • Whether each lane's traffic is symmetric or lopsided

Usage
-----
    heatmap = HeatmapAccumulator(frame_h, frame_w)

    # Each frame, after lane_mgr.update():
    heatmap.update(active_tracks)

    # At session end:
    heatmap.save(background_frame)   # overlay on last video frame
"""

from __future__ import annotations

import cv2
import numpy as np
import os
from typing import List, Optional
import config


class HeatmapAccumulator:
    """
    Accumulates vehicle centroid hits in a floating-point density array
    and renders a colour heatmap on demand.
    """

    def __init__(self, frame_h: int, frame_w: int):
        self._h = frame_h
        self._w = frame_w
        # Float32 density grid — each centroid visit adds 1.0
        self._density = np.zeros((frame_h, frame_w), dtype=np.float32)
        self._total_hits = 0

    # ── Accumulation ──────────────────────────────────────────────────────────

    def update(self, active_tracks) -> None:
        """Record centroid positions of all confirmed tracks this frame."""
        for t in active_tracks:
            cx, cy = t.get_center()
            if 0 <= cx < self._w and 0 <= cy < self._h:
                self._density[cy, cx] += 1.0
                self._total_hits += 1

    # ── Rendering ─────────────────────────────────────────────────────────────

    def render(self, background: Optional[np.ndarray] = None,
               alpha: float = 0.55) -> np.ndarray:
        """
        Render the heatmap as a BGR image.

        Args:
            background : optional BGR frame to blend under the heatmap.
                         If None, a black canvas is used.
            alpha      : heatmap opacity (0=transparent, 1=opaque).

        Returns:
            BGR image (same size as frame).
        """
        blur_k = getattr(config, 'HEATMAP_BLUR', 31)
        # Ensure blur kernel is odd
        if blur_k % 2 == 0:
            blur_k += 1

        # Blur the density map
        blurred = cv2.GaussianBlur(self._density, (blur_k, blur_k), 0)

        # Normalise to 0-255
        max_val = blurred.max()
        if max_val > 0:
            normalised = (blurred / max_val * 255).astype(np.uint8)
        else:
            normalised = np.zeros_like(blurred, dtype=np.uint8)

        # Apply colour map (COLORMAP_JET: blue=cold, red=hot)
        coloured = cv2.applyColorMap(normalised, cv2.COLORMAP_JET)

        # Blend with background
        if background is not None:
            bg = cv2.resize(background, (self._w, self._h))
        else:
            bg = np.zeros((self._h, self._w, 3), dtype=np.uint8)

        # Only colour pixels that have at least some density
        mask = (normalised > 8).astype(np.float32)[:, :, np.newaxis]
        blended = (coloured * mask * alpha
                   + bg * (1 - mask * alpha)).astype(np.uint8)

        # Overlay title and stats
        cv2.putText(blended, "VEHICLE OCCUPANCY HEATMAP",
                    (10, 28), 0, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(blended, f"Total centroid hits: {self._total_hits}",
                    (10, 52), 0, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

        # Colour-scale legend (bottom-left)
        self._draw_legend(blended)

        return blended

    @staticmethod
    def _draw_legend(frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        bar_x, bar_y = 10, h - 30
        bar_w, bar_h = 150, 14
        ramp = np.linspace(0, 255, bar_w, dtype=np.uint8).reshape(1, bar_w)
        ramp_bgr = cv2.applyColorMap(ramp, cv2.COLORMAP_JET)   # (1, W, 3)
        ramp_bgr = np.repeat(ramp_bgr, bar_h, axis=0)           # (H, W, 3)
        frame[bar_y: bar_y + bar_h, bar_x: bar_x + bar_w] = ramp_bgr
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + bar_w, bar_y + bar_h), (180, 180, 180), 1)
        cv2.putText(frame, "Low", (bar_x, bar_y - 3),
                    0, 0.35, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, "High", (bar_x + bar_w - 22, bar_y - 3),
                    0, 0.35, (180, 180, 180), 1, cv2.LINE_AA)

    # ── Save ──────────────────────────────────────────────────────────────────

    def save(self, background: Optional[np.ndarray] = None) -> Optional[str]:
        """Render and save the heatmap PNG. Returns the output path or None."""
        if not getattr(config, 'HEATMAP_ENABLED', True):
            return None
        if self._total_hits == 0:
            print("[Heatmap] No data accumulated — skipping save.")
            return None

        out_path = getattr(config, 'HEATMAP_OUTPUT', './output/heatmap.png')
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

        img = self.render(background)
        cv2.imwrite(out_path, img)
        print(f"[Heatmap] Saved to: {out_path}  ({self._total_hits} hits)")
        return out_path

    def reset(self):
        self._density[:] = 0
        self._total_hits = 0
