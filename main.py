"""
main.py — Vehicle Detection, Classification & Counting System
=============================================================
Based on: "A Lightweight Moving Vehicle Classification System Through
           Attention-Based Method and Deep Learning"
           Nasaruddin et al., IEEE Access, 2019

Architecture (mirrors the paper's two-module pipeline):
  Frame → [Module 1: Bilateral Texture Attention Detector]
        → ROI (Attention Region)
        → [Module 2: YOLOv3 Fine-Grained Classifier]
        → Detections → [IOU Tracker] → Vehicle Counts

Improvements over original project:
  ✓ Paper's bilateral texture replaces MOG2 background subtraction
  ✓ YOLOv3 deep CNN replaces naive aspect-ratio heuristic (car/truck only)
  ✓ 4-class classification: Car, Motorcycle, Bus, Truck
  ✓ IOU-based tracking (vs. simple proximity matching)
  ✓ Majority-vote label smoothing across frames
  ✓ Bi-directional counting with per-class breakdown
  ✓ Direction arrows on tracked vehicles
  ✓ Configurable via config.py
  ✓ CLI arguments for flexible usage
  ✓ Optional video output saving
  ✓ FPS display and performance monitoring

Usage:
  python main.py
  python main.py --video ./Videos/video.mp4
  python main.py --video ./Videos/video.mp4 --save
  python main.py --video ./Videos/video.mp4 --show-mask
  python main.py --video 0  (webcam)
  python main.py --help
"""

import cv2
import numpy as np
import time
import argparse
import os
import sys

# ── Import our modules ────────────────────────────────────────────────────────
import config
from attention_detector import BilateralTextureDetector
from yolo_classifier    import YOLOv3Classifier, HeuristicClassifier
from vehicle_tracker    import VehicleTracker
from visualizer         import Visualizer
from lane_detector      import LaneManager
from event_logger       import EventLogger
from heatmap            import HeatmapAccumulator
import report_generator


# ─────────────────────────────────────────────────────────────────────────────
# CLI Argument Parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Attention-Based Vehicle Detection & Classification System",
        formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--video", type=str, default=config.VIDEO_SOURCE,
                   help="Path to input video file or camera index (default: config.VIDEO_SOURCE)")
    p.add_argument("--save", action="store_true",
                   help="Save the output video to config.OUTPUT_VIDEO")
    p.add_argument("--show-mask", action="store_true",
                   help="Show the bilateral texture attention mask in a separate window")
    p.add_argument("--no-yolo", action="store_true",
                   help="Force heuristic fallback classifier (skip YOLO even if weights exist)")
    p.add_argument("--conf", type=float, default=config.YOLO_CONF_THRESHOLD,
                   help=f"YOLO confidence threshold (default: {config.YOLO_CONF_THRESHOLD})")
    p.add_argument("--skip", type=int, default=1,
                   help="Process every Nth frame (1=all frames, 2=every other frame, etc.)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Open video source
# ─────────────────────────────────────────────────────────────────────────────

def open_video(source: str) -> cv2.VideoCapture:
    # Allow integer camera index as string
    try:
        src = int(source)
    except ValueError:
        src = source
        if not os.path.exists(src):
            print(f"[ERROR] Video file not found: {src}")
            sys.exit(1)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        sys.exit(1)
    return cap


# ─────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    config.YOLO_CONF_THRESHOLD = args.conf  # Allow CLI override

    print("=" * 60)
    print("  Attention-Based Vehicle Classification System")
    print("  Based on: Nasaruddin et al., IEEE Access 2019")
    print("=" * 60)

    # ── Open video ───────────────────────────────────────────────────────────
    cap = open_video(args.video)
    ret, probe = cap.read()
    if not ret:
        print("[ERROR] Failed to read first frame.")
        sys.exit(1)
    probe = cv2.resize(probe, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
    frame_h, frame_w = probe.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # rewind

    print(f"[INFO] Video  : {args.video}")
    print(f"[INFO] Frame  : {frame_w}×{frame_h}")

    # ── Initialise modules ───────────────────────────────────────────────────
    print("[INFO] Initialising Bilateral Texture Attention Detector ...")
    attention = BilateralTextureDetector(frame_shape=(frame_h, frame_w))

    print("[INFO] Loading YOLOv3 Classifier ...")
    yolo = None if args.no_yolo else YOLOv3Classifier()
    if (yolo is None) or (not yolo.is_available):
        print("[INFO] Using Heuristic fallback classifier.")
        classifier = HeuristicClassifier()
        use_yolo   = False
        mode_str   = "Heuristic"
    else:
        classifier = yolo
        use_yolo   = True
        mode_str   = "YOLOv3"

    print(f"[INFO] Classifier: {mode_str}")

    tracker = VehicleTracker()
    tracker.video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    viz     = Visualizer()

    # ── Lane manager (needs frame width) ─────────────────────────────────────
    lane_mgr = LaneManager(frame_width=frame_w, frame_height=frame_h)
    print(f"[INFO] Lane detection: {len(lane_mgr.lanes)} lanes "
          f"({'manual overrides' if config.LANE_DIRECTION_OVERRIDE else 'auto-inferred'})")

    # ── Event logger ─────────────────────────────────────────────────────────
    event_log = EventLogger()

    # ── Heatmap accumulator ───────────────────────────────────────────────────
    heatmap = HeatmapAccumulator(frame_h, frame_w)

    # ── Video writer ─────────────────────────────────────────────────────────
    writer = None
    if args.save:
        os.makedirs(os.path.dirname(config.OUTPUT_VIDEO) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(config.OUTPUT_VIDEO, fourcc, fps_out,
                                 (frame_w, frame_h))
        print(f"[INFO] Saving output to: {config.OUTPUT_VIDEO}")

    # ── Output directories ───────────────────────────────────────────────────
    os.makedirs("./detected_vehicles", exist_ok=True)

    print("[INFO] Press 'q' or ESC to quit  |  'r' to reset BG model  |  's' to save frame")
    print("[INFO] Starting detection loop ...\n")

    # ── Frame loop ───────────────────────────────────────────────────────────
    frame_idx   = 0
    fps_timer   = time.time()
    fps_display = 0.0
    fps_count   = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video.")
            break

        frame_idx += 1
        if frame_idx % args.skip != 0:
            continue

        frame = cv2.resize(frame, (frame_w, frame_h))

        # ── FPS calculation ─────────────────────────────────────────────────
        fps_count += 1
        if fps_count >= 15:
            elapsed     = time.time() - fps_timer
            fps_display = fps_count / elapsed
            fps_count   = 0
            fps_timer   = time.time()

        # ═══════════════════════════════════════════════════════════════
        # MODULE 1: Bilateral Texture Attention Detection (Paper §II-A)
        # ═══════════════════════════════════════════════════════════════
        fg_mask, debug_view, contours = attention.process(frame)
        roi, roi_bbox = attention.get_attention_roi(frame, contours)

        # ═══════════════════════════════════════════════════════════════
        # MODULE 2: Fine-Grained Classification (Paper §II-B)
        # ═══════════════════════════════════════════════════════════════
        detections = []

        if use_yolo:
            if roi is not None:
                # Paper: feed attention region to YOLO, not full frame
                roi_offset = (roi_bbox[0], roi_bbox[1]) if roi_bbox else (0, 0)
                detections = yolo.classify(roi, roi_offset=roi_offset)

            # Fallback: if ROI gave no detections, try individual contours
            if not detections:
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area < config.MIN_CONTOUR_AREA:
                        continue
                    x, y, w, h = cv2.boundingRect(contour)
                    pad = 5
                    x1 = max(0, x - pad); y1 = max(0, y - pad)
                    x2 = min(frame_w, x + w + pad); y2 = min(frame_h, y + h + pad)
                    contour_roi = frame[y1:y2, x1:x2]
                    dets = yolo.classify(contour_roi, roi_offset=(x1, y1))
                    detections.extend(dets)

        else:
            # Heuristic: classify each contour bounding box
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < config.MIN_CONTOUR_AREA:
                    continue
                bbox = cv2.boundingRect(contour)
                det  = classifier.classify(bbox)
                detections.append(det)

        # ═══════════════════════════════════════════════════════════════
        # TRACKING — IOU-based multi-object tracking
        # ═══════════════════════════════════════════════════════════════
        active_tracks = tracker.update(detections)

        # ═══════════════════════════════════════════════════════════════
        # LANE IDENTIFICATION — assign each track to a lane & vote
        # ═══════════════════════════════════════════════════════════════
        lane_changes, wrong_ways = lane_mgr.update(active_tracks, frame_idx)

        # Log any events that fired this frame
        event_log.log_crossings(active_tracks, frame_idx)
        event_log.log_speeding(active_tracks, frame_idx)
        event_log.log_lane_events(lane_changes, wrong_ways, frame_idx)

        # Accumulate heatmap data
        heatmap.update(active_tracks)

        # Console alerts for wrong-way detections
        for ev in wrong_ways:
            print(f"  {ev}")

        # ═══════════════════════════════════════════════════════════════
        # VISUALISATION
        # ═══════════════════════════════════════════════════════════════
        display = frame.copy()
        viz.draw_lanes(display, lane_mgr.lanes)         # ← lane overlays first
        viz.draw_counting_lines(display)
        viz.draw_attention_roi(display, roi_bbox)
        viz.draw_tracks(display, active_tracks)
        viz.draw_hud(display, tracker.get_counts(), fps_display, mode_str,
                     lanes=lane_mgr.lanes)

        # ── Optional: show attention mask window ─────────────────────
        if args.show_mask and debug_view is not None:
            mask_display = cv2.resize(debug_view, (frame_w // 2, frame_h // 2))
            cv2.imshow("Attention Mask (Bilateral Texture)", mask_display)

        # ── Main window ──────────────────────────────────────────────
        cv2.imshow("Vehicle Detection System", display)

        # ── Save video ───────────────────────────────────────────────
        if writer:
            writer.write(display)

        # ── Keyboard controls ────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):           # q or ESC — quit
            print("[INFO] Quit by user.")
            break
        elif key == ord('r'):               # r — reset BG model
            attention.reset()
            tracker.reset()
            lane_mgr.reset()
            event_log.reset()
            heatmap.reset()
            print("[INFO] Background model, tracker, lane manager and heatmap reset.")
        elif key == ord('s'):               # s — save current frame
            fname = f"./detected_vehicles/snapshot_{frame_idx}.png"
            cv2.imwrite(fname, display)
            print(f"[INFO] Saved snapshot: {fname}")

    # ── Cleanup ──────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    event_log.close()

    # ── Post-session artefacts ────────────────────────────────────────────────
    print("\n[INFO] Generating post-session artefacts ...")
    heatmap.save(background=frame if 'frame' in dir() else None)
    report_generator.generate(lane_mgr, tracker)

    # ── Final report ─────────────────────────────────────────────────────────
    counts = tracker.get_counts()
    print("\n" + "=" * 60)
    print("  FINAL REPORT")
    print("=" * 60)
    print(f"  Total vehicles going UP   : {counts['total_up']}")
    print(f"  Total vehicles going DOWN : {counts['total_down']}")
    print(f"  Total counted             : {counts['total_up'] + counts['total_down']}")
    if counts.get('by_class'):
        print("\n  Breakdown by class:")
        for label, dirs in counts['by_class'].items():
            print(f"    {label:<12} UP={dirs['up']}  DOWN={dirs['down']}")

    # ── Speed summary ─────────────────────────────────────────────────────────
    if getattr(config, 'SPEED_ESTIMATION', False):
        all_speeds = [t.speed_kmh for t in tracker.tracks if t.speed_kmh > 1.0]
        if all_speeds:
            print(f"\n  Speed stats (km/h):  "
                  f"avg={sum(all_speeds)/len(all_speeds):.1f}  "
                  f"max={max(all_speeds):.1f}  "
                  f"limit={config.SPEED_LIMIT_KMPH}")
            speeders = [s for s in all_speeds if s > config.SPEED_LIMIT_KMPH]
            print(f"  Speeding vehicles   : {len(speeders)} "
                  f"({100*len(speeders)/len(all_speeds):.0f}% of tracked)")

    # ── Lane summary ──────────────────────────────────────────────────────────
    print("\n  Lane Summary:")
    for lane in lane_mgr.lanes:
        dir_str = lane.direction.upper() if lane.direction else "undecided"
        print(f"    Lane {lane.id + 1}  ({dir_str:10})  "
              f"crossing UP={lane.total_up}  DOWN={lane.total_down}  "
              f"[votes: {lane.vote_summary()}]")
    print("=" * 60)


if __name__ == "__main__":
    main()
