"""
config.py — Central configuration for the Vehicle Detection System
Based on: "A Lightweight Moving Vehicle Classification System Through
           Attention-Based Method and Deep Learning" (Nasaruddin et al., 2019)
"""

# ─── VIDEO INPUT ────────────────────────────────────────────────────────────────
VIDEO_SOURCE = "./Videos/video.mp4"   # Path to input video (or 0 for webcam)
OUTPUT_VIDEO  = "./output/result.avi" # Path to save output video (None to skip)
FRAME_WIDTH   = 900                   # Resize width (paper uses 1280; lower = faster)
FRAME_HEIGHT  = 500                   # Resize height

# ─── ATTENTION MODULE (Paper Section II-A) ──────────────────────────────────────
# Bilateral filter parameters (paper: kernel=8, sigma_color=150, sigma_spatial=150)
BILATERAL_D          = 9       # Diameter of pixel neighbourhood
BILATERAL_SIGMA_COLOR   = 150  # Filter sigma in color space
BILATERAL_SIGMA_SPATIAL = 150  # Filter sigma in coordinate space

# Block-based texture parameters
BLOCK_SIZE = 4                 # Paper uses 4×4 pixel blocks for bitmap generation

# Hamming distance threshold for foreground/background decision
# Lower → more sensitive (catches more motion, incl. noise)
# Higher → less sensitive (only catches significant motion)
HAMMING_THRESHOLD = 12         # Paper: distance > 12 → foreground

# Background model update rate (0.0–1.0); lower = slower adaptation
BG_LEARNING_RATE = 0.01        # Equivalent to paper's α (alpha)

# Minimum contour area to consider as a vehicle (filters tiny noise blobs)
MIN_CONTOUR_AREA = 800         # pixels²

# Morphological kernel sizes for cleaning the foreground mask
MORPH_OPEN_KERNEL  = (3, 3)    # Removes small noise spots
MORPH_CLOSE_KERNEL = (15, 15)  # Fills holes inside detected vehicles

# ─── YOLO CLASSIFIER (Paper Section II-B) ───────────────────────────────────────
YOLO_CFG     = "./yolo/yolov3.cfg"         # YOLOv3 config file
YOLO_WEIGHTS = "./yolo/yolov3.weights"     # Pre-trained weights
YOLO_NAMES   = "./yolo/coco.names"         # Class names file
YOLO_INPUT_SIZE = 416                      # Input resolution (paper: 284×378 crop fed in)
YOLO_CONF_THRESHOLD = 0.40                 # Minimum confidence to accept a detection
YOLO_NMS_THRESHOLD  = 0.40                 # Non-Maximum Suppression overlap threshold

# COCO class IDs that correspond to vehicles (index from coco.names)
# car=2, motorcycle=3, bus=5, truck=7  (0-indexed)
VEHICLE_CLASS_IDS = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

# ─── VEHICLE TRACKER ────────────────────────────────────────────────────────────
MAX_TRACK_AGE  = 8     # Frames before a tracked vehicle is removed if unseen
IOU_MATCH_THRESH = 0.3 # Minimum IOU to match a new detection to an existing track

# ─── COUNTING LINES ─────────────────────────────────────────────────────────────
# Vertical positions (in pixels) for up/down counting lines
COUNT_LINE_UP   = 380  # Vehicles crossing upward counted here
COUNT_LINE_DOWN = 200  # Vehicles crossing downward counted here
UP_LIMIT    = 170      # Upper boundary of the detection zone
DOWN_LIMIT  = 460      # Lower boundary of the detection zone
LINE_OFFSET = 8        # Pixel tolerance for line crossing detection

# ─── LANE IDENTIFICATION ────────────────────────────────────────────────────
# How many vertical lanes to divide the frame into (left→right).
# For a typical two-way road set this to 2.
LANE_COUNT = 2

# Minimum cumulative direction votes before a lane is auto-labelled.
# Increase if you see jittery labels; decrease for faster labelling.
LANE_MIN_VOTES = 10

# Optional hard-coded lane directions.
# Keys are 0-based lane indices (0 = leftmost lane).
# Values: 'up'  → lane is the "going"  / outbound direction
#         'down'→ lane is the "back"   / inbound  direction
# Leave empty {} to use automatic inference from tracked vehicle movement.
# Example for a two-lane road where left=going, right=back:
#   LANE_DIRECTION_OVERRIDE = {0: 'up', 1: 'down'}
LANE_DIRECTION_OVERRIDE: dict = {}

# ─── POLYGON LANE BOUNDARIES (optional, overrides equal-strip splitting) ────
# Define each lane as a quadrilateral in (x, y) pixel coordinates.
# Points should be listed in order: top-left, top-right, bottom-right, bottom-left.
# If this list is non-empty it takes priority over LANE_COUNT equal strips.
#
# Example for a two-lane road filmed with perspective (900×500 frame):
#   LANE_POLYGONS = [
#       [(0, 0), (450, 0), (450, 500), (0, 500)],    # Lane 1 – left half
#       [(450, 0), (900, 0), (900, 500), (450, 500)], # Lane 2 – right half
#   ]
#
# For a perspective-correct road (vanishing point at centre-top):
#   LANE_POLYGONS = [
#       [(0, 500), (390, 200), (450, 200), (50, 500)],   # Lane 1
#       [(50, 500), (450, 200), (510, 200), (900, 500)],  # Lane 2
#   ]
LANE_POLYGONS: list = []   # empty = use equal vertical strips

# ─── WRONG-WAY DETECTION ────────────────────────────────────────────────────
# Enable/disable wrong-way alerts on the display.
WRONG_WAY_DETECTION = True

# Minimum frames a vehicle must travel against the lane direction before
# it is flagged (prevents false positives from slow / briefly reversing vehicles).
WRONG_WAY_MIN_FRAMES = 8

# ─── LANE CHANGE DETECTION ──────────────────────────────────────────────────
LANE_CHANGE_DETECTION = True

# ─── EVENT LOGGING ──────────────────────────────────────────────────────────
# Write CSV log of crossings, lane changes, and wrong-way events.
LOG_EVENTS        = True
LOG_FILE          = "./output/events.csv"

# ─── SPEED ESTIMATION ───────────────────────────────────────────────────────
# Enable pixel-displacement → km/h conversion.
# Calibration: measure a known real-world distance in your video in pixels,
# then set SPEED_PIXELS_PER_METER = measured_pixels / real_metres.
# Example: a lane that is 3 m wide and spans 24 px in the frame → 24/3 = 8.0
SPEED_ESTIMATION       = True
SPEED_PIXELS_PER_METER = 8.0   # pixels per real-world metre
SPEED_LIMIT_KMPH       = 60    # vehicles above this are flagged on-screen + in log
SPEED_SMOOTH_FRAMES    = 6     # rolling-average window (frames) to smooth jitter

# ─── OCCUPANCY HEATMAP ──────────────────────────────────────────────────────
# Accumulate centroid positions and save a colour heatmap PNG at session end.
HEATMAP_ENABLED = True
HEATMAP_OUTPUT  = "./output/heatmap.png"
HEATMAP_BLUR    = 31     # Gaussian blur radius (must be odd); higher = smoother

# ─── SESSION REPORT ─────────────────────────────────────────────────────────
# Generate a self-contained HTML report from events.csv at session end.
REPORT_ENABLED = True
REPORT_OUTPUT  = "./output/report.html"

# ─── VISUALIZATION ──────────────────────────────────────────────────────────────
SHOW_ATTENTION_MASK = True   # Show the bilateral texture mask in a second window
SHOW_FPS            = True   # Display frames-per-second on the output
SHOW_CONFIDENCE     = True   # Display YOLO confidence score on bounding boxes
FONT = 0                     # cv2.FONT_HERSHEY_SIMPLEX

# Per-class bounding box colors (BGR)
CLASS_COLORS = {
    "Car":        (0,   200, 255),   # Orange
    "Motorcycle": (0,   255,   0),   # Green
    "Bus":        (255, 180,   0),   # Blue-ish
    "Truck":      (0,   0,   255),   # Red
    "Vehicle":    (200, 200, 200),   # Grey fallback
}
