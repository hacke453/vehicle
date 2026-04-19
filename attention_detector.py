"""
attention_detector.py — Bilateral Texture Attention Module
Implements Paper Section II-A: "Attention-Based Detection"

Key idea from paper:
  1. Apply bilateral filter to frame → Ibilateral (smooth noise, preserve edges)
  2. Divide Ibilateral into non-overlapping n×n blocks
  3. Compute mean per block → binary bitmap BMbil (0 if pixel < mean, else 1)
  4. Maintain background BG model (BMmod) from previous frames
  5. Compute Hamming distance between observed bitmap and BG model
  6. Blocks exceeding the threshold → foreground (moving vehicle)
  7. Apply morphology + find contours → attention region (bounding ROI)
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List
import config


class BilateralTextureDetector:
    """
    Attention-based moving vehicle detector using bilateral texture.
    Directly implements the method described in Nasaruddin et al. (2019).
    """

    def __init__(
        self,
        frame_shape: Tuple[int, int],          # (height, width) of input frames
        block_size: int        = config.BLOCK_SIZE,
        hamming_threshold: int = config.HAMMING_THRESHOLD,
        learning_rate: float   = config.BG_LEARNING_RATE,
        bilateral_d: int       = config.BILATERAL_D,
        sigma_color: float     = config.BILATERAL_SIGMA_COLOR,
        sigma_spatial: float   = config.BILATERAL_SIGMA_SPATIAL,
    ):
        self.h, self.w    = frame_shape
        self.block_size   = block_size
        self.threshold    = hamming_threshold
        self.lr           = learning_rate
        self.bilateral_d  = bilateral_d
        self.sigma_color  = sigma_color
        self.sigma_spatial = sigma_spatial

        # Compute grid dimensions (number of blocks in each dimension)
        self.grid_h = self.h // block_size
        self.grid_w = self.w // block_size

        # Background model: stores the reference bitmap for each block
        # Shape: (grid_h, grid_w, block_size, block_size)  dtype: float32 [0,1]
        self.bg_model: Optional[np.ndarray] = None
        self.frame_count = 0

        # Morphology kernels for cleaning the foreground mask
        self.kernel_open  = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, config.MORPH_OPEN_KERNEL)
        self.kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, config.MORPH_CLOSE_KERNEL)

    # ──────────────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ──────────────────────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List]:
        """
        Main processing pipeline.

        Returns:
            fg_mask      : Binary foreground mask (uint8, 0/255)
            debug_bitmap : Visualisable bitmap map for inspection window
            contours     : List of contours from foreground mask
        """
        # Step 1 — Bilateral filtering (paper: GPU-CUDA accelerated; here: CPU)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bilateral = cv2.bilateralFilter(
            gray, self.bilateral_d, self.sigma_color, self.sigma_spatial)

        # Step 2 — Generate block-based binary bitmap
        bm_obs = self._generate_bitmap(bilateral)

        # Step 3 — Initialise BG model on first frame
        if self.bg_model is None:
            self.bg_model = bm_obs.astype(np.float32)
            fg_mask = np.zeros((self.h, self.w), dtype=np.uint8)
            return fg_mask, fg_mask, []

        # Step 4 — Compute per-block Hamming distances
        hamming_map = self._hamming_distance_map(bm_obs)

        # Step 5 — Threshold to get foreground block mask
        fg_block_mask = (hamming_map > self.threshold).astype(np.uint8)

        # Step 6 — Expand block mask back to pixel resolution
        fg_pixel_mask = self._blocks_to_pixels(fg_block_mask)

        # Step 7 — Morphological cleanup
        fg_mask = cv2.morphologyEx(fg_pixel_mask * 255, cv2.MORPH_OPEN,
                                   self.kernel_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE,
                                   self.kernel_close)

        # Step 8 — Find contours
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Step 9 — Update BG model adaptively (paper's online update rule)
        self._update_bg_model(bm_obs, fg_block_mask)

        self.frame_count += 1

        # Build debug visualisation (bitmap overlay)
        debug = self._build_debug_view(hamming_map)

        return fg_mask, debug, contours

    def get_attention_roi(
        self, frame: np.ndarray, contours: List
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple]]:
        """
        Paper Step: Merge all foreground contours into a single
        'attention bounding box' (the ROI fed to YOLOv3).

        Returns:
            roi   : Cropped attention region (or None if no motion)
            bbox  : (x, y, w, h) of the attention bounding box
        """
        valid = [c for c in contours
                 if cv2.contourArea(c) >= config.MIN_CONTOUR_AREA]
        if not valid:
            return None, None

        # Merge all valid contours into one master bounding box
        all_pts = np.vstack(valid)
        x, y, w, h = cv2.boundingRect(all_pts)

        # Add small padding so vehicles at edges aren't clipped
        pad = 10
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(frame.shape[1] - x, w + 2 * pad)
        h = min(frame.shape[0] - y, h + 2 * pad)

        roi = frame[y:y + h, x:x + w]
        return roi, (x, y, w, h)

    def reset(self):
        """Reset the background model (e.g., after scene change)."""
        self.bg_model = None
        self.frame_count = 0

    # ──────────────────────────────────────────────────────────────────────────
    # INTERNAL HELPERS
    # ──────────────────────────────────────────────────────────────────────────

    def _generate_bitmap(self, gray_img: np.ndarray) -> np.ndarray:
        """
        Paper Eq.: For each n×n block, compute mean.
        If pixel value < mean → 0; else → 1  (binary bitmap BMbil).

        Returns array of shape (grid_h, grid_w, block_size, block_size).
        """
        # Crop to exact multiple of block_size
        crop_h = self.grid_h * self.block_size
        crop_w = self.grid_w * self.block_size
        img = gray_img[:crop_h, :crop_w].astype(np.float32)

        # Reshape into blocks: (grid_h, block_size, grid_w, block_size)
        blocks = img.reshape(self.grid_h, self.block_size,
                             self.grid_w, self.block_size)
        # Transpose to (grid_h, grid_w, block_size, block_size)
        blocks = blocks.transpose(0, 2, 1, 3)

        # Compute per-block mean (shape: grid_h × grid_w)
        means = blocks.mean(axis=(2, 3), keepdims=True)

        # Binary bitmap: 1 if pixel >= mean, else 0
        bitmap = (blocks >= means).astype(np.float32)
        return bitmap

    def _hamming_distance_map(self, bm_obs: np.ndarray) -> np.ndarray:
        """
        Paper Eq. (1):
          Dist(BMbil_obs, BMmod) = Σ Σ (b_ij_obs XOR b_ij_mod)

        XOR on binary float arrays: difference = |a - b| for binary values.
        Returns (grid_h × grid_w) map of integer Hamming distances.
        """
        # XOR equivalent for binary float arrays
        xor = np.abs(bm_obs - self.bg_model).round()
        # Sum differences over each block's pixels
        hamming = xor.sum(axis=(2, 3))   # shape: (grid_h, grid_w)
        return hamming

    def _blocks_to_pixels(self, block_mask: np.ndarray) -> np.ndarray:
        """
        Upsample block-resolution mask (grid_h × grid_w)
        back to pixel resolution (h × w).
        """
        crop_h = self.grid_h * self.block_size
        crop_w = self.grid_w * self.block_size
        pixel_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        # Repeat each block value across its pixels
        upsampled = np.repeat(
            np.repeat(block_mask, self.block_size, axis=0),
            self.block_size, axis=1
        )
        pixel_mask[:crop_h, :crop_w] = upsampled
        return pixel_mask

    def _update_bg_model(
        self,
        bm_obs: np.ndarray,
        fg_mask: np.ndarray
    ):
        """
        Online background model update (paper's adaptive update rule).
        Only update BG where the block is classified as BACKGROUND.
        This prevents vehicles from being 'absorbed' into the background model.

        bg_model ← (1 - lr) * bg_model + lr * bm_obs   [BG blocks only]
        """
        # Expand fg_mask to match block shape for masking
        bg_flag = (fg_mask == 0)[:, :, np.newaxis, np.newaxis]  # (gh,gw,1,1)
        self.bg_model = np.where(
            bg_flag,
            (1.0 - self.lr) * self.bg_model + self.lr * bm_obs,
            self.bg_model
        )

    def _build_debug_view(self, hamming_map: np.ndarray) -> np.ndarray:
        """
        Build a colour-coded debug image showing Hamming distance intensity.
        Hot colours = high distance (moving/foreground).
        Cool colours = low distance (static/background).
        """
        # Normalise hamming map to 0-255
        norm = cv2.normalize(hamming_map.astype(np.float32), None,
                             0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        # Upsample to pixel resolution
        crop_h = self.grid_h * self.block_size
        crop_w = self.grid_w * self.block_size
        upsampled = cv2.resize(norm, (crop_w, crop_h),
                               interpolation=cv2.INTER_NEAREST)
        # Full frame (pad if needed)
        canvas = np.zeros((self.h, self.w), dtype=np.uint8)
        canvas[:crop_h, :crop_w] = upsampled
        # Apply colour map
        debug_color = cv2.applyColorMap(canvas, cv2.COLORMAP_JET)
        return debug_color
