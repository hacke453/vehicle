"""
yolo_classifier.py — YOLOv3 Fine-Grained Vehicle Classification
Implements Paper Section II-B: "Efficient Fine-Grained Classification"

Paper uses a custom-trained YOLOv3 on 49,652 annotated Indonesian frames.
Here we use YOLOv3 pre-trained on COCO which includes all 4 vehicle classes:
  - Car (COCO class 2)
  - Motorcycle (COCO class 3)
  - Bus (COCO class 5)
  - Truck (COCO class 7)
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import os
import config


class YOLOv3Classifier:
    """
    Wraps OpenCV's DNN module to run YOLOv3 inference.
    Accepts the attention region (ROI) extracted by BilateralTextureDetector
    and returns vehicle detections with class labels and confidence scores.
    """

    def __init__(self):
        self.net         = None
        self.output_layers: List[str] = []
        self.class_names: List[str]   = []
        self.loaded      = False
        self._load_model()

    # ──────────────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ──────────────────────────────────────────────────────────────────────────

    def classify(
        self,
        roi: np.ndarray,
        roi_offset: Tuple[int, int] = (0, 0)
    ) -> List[Dict]:
        """
        Run YOLOv3 on the given ROI image.

        Args:
            roi        : Cropped attention region (BGR image)
            roi_offset : (x, y) offset of the ROI in the original frame,
                         used to convert detection coordinates back to frame space.

        Returns:
            List of dicts with keys:
              'label'      : str  (e.g. "Car")
              'confidence' : float (0–1)
              'bbox'       : (x, y, w, h) in original frame coordinates
              'class_id'   : int
        """
        if not self.loaded or roi is None or roi.size == 0:
            return []

        h, w = roi.shape[:2]
        if h < 10 or w < 10:   # Too small to classify meaningfully
            return []

        # Create blob from ROI (paper feeds attention region directly to YOLO)
        blob = cv2.dnn.blobFromImage(
            roi,
            scalefactor=1.0 / 255.0,
            size=(config.YOLO_INPUT_SIZE, config.YOLO_INPUT_SIZE),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False
        )
        self.net.setInput(blob)
        layer_outputs = self.net.forward(self.output_layers)

        # Parse detections
        detections = self._parse_outputs(layer_outputs, w, h)

        # Apply Non-Maximum Suppression
        detections = self._apply_nms(detections)

        # Convert ROI-relative coords → original frame coords
        ox, oy = roi_offset
        for det in detections:
            x, y, dw, dh = det['bbox']
            det['bbox'] = (x + ox, y + oy, dw, dh)

        return detections

    def classify_full_frame(self, frame: np.ndarray) -> List[Dict]:
        """
        Fallback: run YOLO on the full frame (when no attention ROI found).
        Useful for frames with very slow-moving vehicles or initialisation.
        """
        return self.classify(frame, roi_offset=(0, 0))

    @property
    def is_available(self) -> bool:
        return self.loaded

    # ──────────────────────────────────────────────────────────────────────────
    # INTERNAL HELPERS
    # ──────────────────────────────────────────────────────────────────────────

    def _load_model(self):
        """Load YOLOv3 weights, config, and class names from disk."""
        cfg_path     = config.YOLO_CFG
        weights_path = config.YOLO_WEIGHTS
        names_path   = config.YOLO_NAMES

        missing = [p for p in [cfg_path, weights_path, names_path]
                   if not os.path.exists(p)]
        if missing:
            print(f"[YOLO] ⚠ Model files not found: {missing}")
            print("[YOLO]   Run  python download_weights.py  to fetch them.")
            print("[YOLO]   Falling back to shape-based heuristic classifier.")
            self.loaded = False
            return

        try:
            self.net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
            # Use CPU backend (set CUDA below if GPU is available)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

            # Get output layer names
            layer_names = self.net.getLayerNames()
            unconnected = self.net.getUnconnectedOutLayers()
            # Handle both OpenCV 4.x return formats
            if isinstance(unconnected[0], (list, np.ndarray)):
                self.output_layers = [layer_names[i[0] - 1] for i in unconnected]
            else:
                self.output_layers = [layer_names[i - 1] for i in unconnected]

            # Load class names
            with open(names_path, "r") as f:
                self.class_names = [line.strip() for line in f.readlines()]

            self.loaded = True
            print(f"[YOLO] ✓ Model loaded  ({len(self.class_names)} classes)")

        except Exception as e:
            print(f"[YOLO] ✗ Failed to load model: {e}")
            self.loaded = False

    def _parse_outputs(
        self,
        layer_outputs: List[np.ndarray],
        frame_w: int,
        frame_h: int
    ) -> List[Dict]:
        """Parse raw YOLO output into detection dicts (vehicle classes only)."""
        detections = []
        for output in layer_outputs:
            for detection in output:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])

                # Only keep vehicle classes we care about
                if class_id not in config.VEHICLE_CLASS_IDS:
                    continue
                if confidence < config.YOLO_CONF_THRESHOLD:
                    continue

                # YOLO returns normalised centre coordinates
                cx = int(detection[0] * frame_w)
                cy = int(detection[1] * frame_h)
                dw = int(detection[2] * frame_w)
                dh = int(detection[3] * frame_h)
                x  = max(0, cx - dw // 2)
                y  = max(0, cy - dh // 2)

                detections.append({
                    'label':      config.VEHICLE_CLASS_IDS[class_id],
                    'confidence': confidence,
                    'bbox':       (x, y, dw, dh),
                    'class_id':   class_id,
                    'cx': cx, 'cy': cy   # keep centre for NMS
                })
        return detections

    def _apply_nms(self, detections: List[Dict]) -> List[Dict]:
        """Apply Non-Maximum Suppression to remove duplicate detections."""
        if not detections:
            return []

        boxes      = [d['bbox'] for d in detections]
        scores     = [d['confidence'] for d in detections]
        class_ids  = [d['class_id'] for d in detections]

        # Run NMS per class to keep class-specific boxes
        indices_keep = []
        for cid in set(class_ids):
            cls_idx = [i for i, c in enumerate(class_ids) if c == cid]
            cls_boxes  = [boxes[i] for i in cls_idx]
            cls_scores = [scores[i] for i in cls_idx]
            nms_idx = cv2.dnn.NMSBoxes(
                cls_boxes, cls_scores,
                config.YOLO_CONF_THRESHOLD,
                config.YOLO_NMS_THRESHOLD
            )
            if len(nms_idx) > 0:
                nms_idx = nms_idx.flatten()
                indices_keep.extend([cls_idx[i] for i in nms_idx])

        return [detections[i] for i in indices_keep]


# ──────────────────────────────────────────────────────────────────────────────
# FALLBACK: Heuristic Classifier (when YOLO weights not available)
# ──────────────────────────────────────────────────────────────────────────────

class HeuristicClassifier:
    """
    Improved version of the original code's shape-based heuristic.
    Classifies vehicles by bounding box aspect ratio and area.
    Used as fallback when YOLO weights are absent.

    Rules (empirical, improved from original):
      Motorcycle : area < 6,000  OR  very narrow box
      Car        : 6,000 ≤ area < 30,000  AND  width/height < 2.8
      Truck      : area ≥ 30,000  OR  very wide box
      Bus        : tall + wide box (approx. square with large area)
    """

    def classify(self, bbox: Tuple[int, int, int, int]) -> Dict:
        x, y, w, h = bbox
        area  = w * h
        ratio = w / max(h, 1)

        if area < 6_000 or (ratio < 0.9 and area < 15_000):
            label = "Motorcycle"
        elif area >= 40_000 and ratio < 2.2:
            label = "Bus"
        elif area >= 25_000 or ratio > 2.8:
            label = "Truck"
        else:
            label = "Car"

        return {'label': label, 'confidence': 0.0, 'bbox': bbox, 'class_id': -1}
