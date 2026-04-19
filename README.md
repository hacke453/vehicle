# Vehicle Detection, Classification & Counting System
### Based on: *"A Lightweight Moving Vehicle Classification System Through Attention-Based Method and Deep Learning"* — Nasaruddin et al., IEEE Access 2019

---

## What This System Does

This system implements the **two-module pipeline** from the research paper and improves on the original basic project code:

```
Input Video Frame
      │
      ▼
┌─────────────────────────────────────────────────┐
│  MODULE 1: Bilateral Texture Attention Detector  │  ← Paper §II-A
│                                                   │
│  1. Bilateral filter (GPU/CPU)                    │
│  2. 4×4 block binary bitmap generation           │
│  3. Hamming distance vs BG model                 │
│  4. Attention ROI = bounding box of motion       │
└────────────────────┬────────────────────────────┘
                     │  ROI (attention region only)
                     ▼
┌─────────────────────────────────────────────────┐
│  MODULE 2: YOLOv3 Fine-Grained Classifier        │  ← Paper §II-B
│                                                   │
│  Car / Motorcycle / Bus / Truck                  │
│  + confidence score + bounding box               │
└────────────────────┬────────────────────────────┘
                     │
                     ▼
             IOU-based Tracker
             Bi-directional counter (UP/DOWN)
             Per-class statistics
```

---

## Improvements Over Original Code

| Feature | Original Code | This System |
|---------|--------------|-------------|
| Background detection | MOG2 | **Bilateral Texture (paper method)** |
| Classification | Aspect ratio heuristic (Car/Truck only) | **YOLOv3 CNN (Car/Bus/Truck/Motorcycle)** |
| Classes | 2 (Car, Truck) | **4 (Car, Bus, Truck, Motorcycle)** |
| Tracking | Euclidean proximity | **IOU-based matching** |
| Label stability | Single-frame | **Majority-vote smoothing** |
| Noise handling | None | **Bilateral filter (swaying trees, jitter)** |
| FPS display | No | **Yes** |
| Confidence scores | No | **Yes** |
| Video save | No | **Yes (--save flag)** |
| Configuration | Hard-coded values | **Centralised config.py** |
| CLI usage | Fixed paths | **Flexible --video, --save, --conf** |

---

## Project Structure

```
vehicle_system/
├── main.py                  # ← RUN THIS
├── config.py                # All tunable parameters
├── attention_detector.py    # Module 1: Bilateral texture (paper §II-A)
├── yolo_classifier.py       # Module 2: YOLOv3 + heuristic fallback
├── vehicle_tracker.py       # IOU tracker + counting logic
├── visualizer.py            # Drawing utilities (HUD, boxes, lines)
├── download_weights.py      # Auto-download YOLOv3 weights
├── requirements.txt         # Python dependencies
└── Videos/
    └── video.mp4            # ← Put your input video here
```

---

## Step-by-Step Setup

### Step 1 — Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Note:** You need `opencv-contrib-python` (not just `opencv-python`) for full functionality.

### Step 2 — Download YOLOv3 weights (~236 MB)

```bash
python download_weights.py
```

This creates a `./yolo/` folder and downloads:
- `yolov3.weights` — pre-trained COCO weights
- `yolov3.cfg` — network architecture config
- `coco.names` — class names file

> **Manual alternative** if automatic download fails:
> 1. Download `yolov3.weights` from https://pjreddie.com/media/files/yolov3.weights
> 2. Download `yolov3.cfg` from https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg
> 3. Download `coco.names` from https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names
> 4. Place all 3 files in `./yolo/`

### Step 3 — Place your video

Copy your input video to:
```
./Videos/video.mp4
```
Or specify a path when running.

### Step 4 — Run the system

```bash
# Basic run (uses ./Videos/video.mp4 by default)
python main.py

# Custom video path
python main.py --video ./Videos/video1.mp4

# Show the bilateral texture attention mask in a second window
python main.py --video ./Videos/video.mp4 --show-mask

# Save the output as a video file
python main.py --video ./Videos/video.mp4 --save

# Lower confidence threshold (detect more vehicles, more false positives)
python main.py --video ./Videos/video.mp4 --conf 0.3

# Process every other frame (faster but less smooth)
python main.py --video ./Videos/video.mp4 --skip 2

# Use webcam (camera index 0)
python main.py --video 0

# Run WITHOUT YOLO (uses heuristic fallback — no weights needed)
python main.py --no-yolo

# All options combined
python main.py --video ./Videos/video.mp4 --save --show-mask --conf 0.35
```

---

## Keyboard Controls (while running)

| Key | Action |
|-----|--------|
| `q` or `ESC` | Quit |
| `r` | Reset background model + tracker |
| `s` | Save snapshot of current frame |

---

## Tuning Parameters (`config.py`)

Key parameters you may want to adjust for your video:

```python
# Sensitivity of motion detection (higher = less sensitive)
HAMMING_THRESHOLD = 12

# Minimum blob size to be considered a vehicle
MIN_CONTOUR_AREA = 800

# Counting line vertical positions (pixels from top)
COUNT_LINE_UP   = 380
COUNT_LINE_DOWN = 200

# YOLO confidence threshold
YOLO_CONF_THRESHOLD = 0.40

# Frame resize (smaller = faster)
FRAME_WIDTH  = 900
FRAME_HEIGHT = 500
```

---

## Troubleshooting

**"YOLO model files not found"**
→ Run `python download_weights.py` first. The system will fall back to heuristic classifier automatically.

**Very slow FPS**
→ Reduce `FRAME_WIDTH`/`FRAME_HEIGHT` in `config.py`, or use `--skip 2` flag.

**Too many false detections (swaying trees, etc.)**
→ Increase `HAMMING_THRESHOLD` (e.g., 15–20) and/or `MIN_CONTOUR_AREA`.

**Vehicles not being detected**
→ Lower `HAMMING_THRESHOLD` (e.g., 8–10) and/or `MIN_CONTOUR_AREA`.

**Counting lines wrong position**
→ Adjust `COUNT_LINE_UP`, `COUNT_LINE_DOWN`, `UP_LIMIT`, `DOWN_LIMIT` in `config.py` to match your video's camera angle.

**`ImportError: No module named 'cv2.bgsegm'`**
→ Install `opencv-contrib-python` instead of `opencv-python`.

---

## System Requirements

- Python 3.8 or higher
- OpenCV 4.5+
- ~500 MB disk space (for YOLO weights)
- RAM: 2 GB minimum, 4 GB recommended
- GPU: Optional (OpenCV uses CPU by default; CUDA can be enabled in `yolo_classifier.py`)

---

## Reference

```
Nasaruddin, N., Muchtar, K., & Afdhal, A. (2019).
A Lightweight Moving Vehicle Classification System Through
Attention-Based Method and Deep Learning.
IEEE Access, 7, 157564–157573.
DOI: 10.1109/ACCESS.2019.2950162
```
