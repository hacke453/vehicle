"""
download_weights.py — Download YOLOv3 model files
===================================================
Downloads the following files into the ./yolo/ directory:
  - yolov3.weights  (~236 MB) — pre-trained COCO weights
  - yolov3.cfg      (~8 KB)   — network architecture
  - coco.names      (~625 B)  — 80 COCO class names

Run once before running main.py:
  python download_weights.py
"""

import os
import sys
import urllib.request

YOLO_DIR = "./yolo"

FILES = {
    "yolov3.weights": "https://pjreddie.com/media/files/yolov3.weights",
    "yolov3.cfg":     "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    "coco.names":     "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
}

# Mirror links (in case primary URLs are unavailable)
MIRRORS = {
    "yolov3.weights": "https://github.com/patrick013/Object-Detection---Yolov3/raw/master/model/yolov3.weights",
    "yolov3.cfg":     "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov3.cfg",
    "coco.names":     "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names",
}


def progress_bar(count, block_size, total_size):
    """Show a simple ASCII download progress bar."""
    if total_size <= 0:
        return
    percent  = min(100, int(count * block_size * 100 / total_size))
    bar_len  = 40
    filled   = int(bar_len * percent / 100)
    bar      = "█" * filled + "░" * (bar_len - filled)
    mb_done  = count * block_size / 1_048_576
    mb_total = total_size / 1_048_576
    print(f"\r  [{bar}] {percent:3d}%  {mb_done:.1f}/{mb_total:.1f} MB",
          end="", flush=True)


def download_file(name: str, url: str, dest: str, mirror: str = None):
    print(f"\n[↓] {name}")
    print(f"    Source: {url}")
    try:
        urllib.request.urlretrieve(url, dest, reporthook=progress_bar)
        print()   # newline after progress bar
        size_mb = os.path.getsize(dest) / 1_048_576
        print(f"    ✓  Saved to {dest}  ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"\n    ✗  Primary URL failed: {e}")
        if mirror:
            print(f"    Trying mirror: {mirror}")
            try:
                urllib.request.urlretrieve(mirror, dest, reporthook=progress_bar)
                print()
                size_mb = os.path.getsize(dest) / 1_048_576
                print(f"    ✓  Saved from mirror  ({size_mb:.1f} MB)")
                return True
            except Exception as e2:
                print(f"\n    ✗  Mirror also failed: {e2}")
        return False


def main():
    print("=" * 60)
    print("  YOLOv3 Model Downloader")
    print("=" * 60)

    os.makedirs(YOLO_DIR, exist_ok=True)

    success_all = True
    for filename, url in FILES.items():
        dest = os.path.join(YOLO_DIR, filename)

        if os.path.exists(dest):
            size_mb = os.path.getsize(dest) / 1_048_576
            print(f"\n[✓] {filename} already exists ({size_mb:.1f} MB) — skipping.")
            continue

        ok = download_file(filename, url, dest, mirror=MIRRORS.get(filename))
        if not ok:
            success_all = False

    print("\n" + "=" * 60)
    if success_all:
        print("  All files downloaded successfully!")
        print("  You can now run:  python main.py")
    else:
        print("  Some files failed to download.")
        print("  Manual download instructions:")
        print()
        print("  1. YOLOv3 weights (~236 MB):")
        print("     https://pjreddie.com/media/files/yolov3.weights")
        print("     → save as ./yolo/yolov3.weights")
        print()
        print("  2. YOLOv3 config:")
        print("     https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg")
        print("     → save as ./yolo/yolov3.cfg")
        print()
        print("  3. COCO names:")
        print("     https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names")
        print("     → save as ./yolo/coco.names")
    print("=" * 60)


if __name__ == "__main__":
    main()
