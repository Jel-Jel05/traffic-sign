"""Team preprocessing pipeline: overlay removal -> resize -> CLAHE -> bilateral.

Recommended full pipeline after experimenting:
    from traffic_sign.preprocessing.preprocess_pipeline import preprocess_pipeline

    clean_img = preprocess_pipeline(img_bgr)

    remember we apply removal before anything to not miz the boundaries 
"""

from functools import lru_cache

import cv2
import numpy as np

from traffic_sign.common import IMG_SIZE
from traffic_sign.preprocessing.preprocess import remove_black_spots, remove_white_circles


# Reuse one OpenCV CLAHE processor instead of recreating it for every image.
@lru_cache(maxsize=1)
def _clahe():
    """Return a cached 4x4 LAB-lightness CLAHE instance (clipLimit=2.0)."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


# Explain: Guard against empty, wrong-dtype, grayscale, or invalid-size inputs
# before any OpenCV transform runs so failures give a clear error message.
def validate_image(img_bgr, size=IMG_SIZE):
    """Validate that `img_bgr` is a non-empty HxWx3 uint8 array and `size` > 0."""
    if (
        not isinstance(img_bgr, np.ndarray)
        or img_bgr.dtype != np.uint8
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.size == 0
    ):
        raise ValueError("Expected a nonempty HxWx3 BGR uint8 image.")
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("size must be a positive integer.")


# Explain: Detects translucent white glare circles at native resolution using
# concentric brightness edges and reverses their alpha blend. Clean images and
# fully clipped pure-white areas are left untouched; input is never mutated.
def remove_white_overlays(img_bgr):
    """Remove translucent white circular glare layers at native resolution."""
    return remove_white_circles(img_bgr)


# Explain: Detects semi-transparent dark/black overlay polygons and spots at
# native resolution, fits their darkening factor, and restores underlying pixels.
# Fully opaque patches and genuine dark digits/symbols are left untouched.
def remove_black_overlays(img_bgr):
    """Remove semi-transparent dark/black overlay spots at native resolution."""
    return remove_black_spots(img_bgr)


# Explain: Runs white-circle removal then black-spot removal at the original
# resolution before resizing or contrast enhancement alters overlay boundaries.
def remove_image_overlays(img_bgr):
    """Remove both translucent white circles and dark spots before resize."""
    without_white = remove_white_overlays(img_bgr)
    return remove_black_overlays(without_white)


# Explain: Scales every sign crop to a square `(size, size)` image. Uses
# INTER_AREA when shrinking to avoid aliasing and INTER_LINEAR when enlarging
# small crops; copies already-sized inputs so callers' arrays stay unchanged.
def resize_image(img_bgr, size=IMG_SIZE):
    """Resize `img_bgr` to `(size, size)` using shrink/enlarge-aware interpolation."""
    height, width = img_bgr.shape[:2]
    if (height, width) == (size, size):
        return img_bgr.copy()
    is_shrinking = height >= size and width >= size
    interp = cv2.INTER_AREA if is_shrinking else cv2.INTER_LINEAR
    return cv2.resize(img_bgr, (size, size), interpolation=interp)


# Explain: Converts BGR to LAB and applies 4x4 tiled CLAHE on the lightness (L)
# channel only. This rescues faint digits in dark or glare-washed crops while
# leaving hue and color channels intact for downstream red/blue features.
def apply_clahe(img_bgr):
    """Enhance local lightness contrast using LAB-L CLAHE without shifting hues."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _clahe().apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# Explain: Applies an edge-preserving bilateral filter (d=5, sigmaColor=25,
# sigmaSpace=2) to smooth grain amplified by overlay reversal and CLAHE while
# keeping sign borders and thin '20'/'30' digit strokes crisp.
def apply_bilateral(img_bgr):
    """Smooth flat-region noise while preserving sign edges and digit strokes."""
    return cv2.bilateralFilter(img_bgr, d=5, sigmaColor=25, sigmaSpace=2)


# Explain: Main entry point for the whole team. Takes any raw BGR uint8 sign
# crop and runs the full ordered pipeline:
#   1) validate_image
#   2) remove_image_overlays (white circles + black spots at native resolution)
#   3) resize_image (square 128x128 by default)
#   4) apply_clahe (local lightness contrast recovery)
#   5) apply_bilateral (edge-preserving denoising)
# Returns a new `(size, size, 3)` BGR uint8 image without modifying the input.
def preprocess_pipeline(img_bgr, *, size=IMG_SIZE, clean_overlays=True):
    """Run the complete preprocessing pipeline on a raw BGR uint8 image."""
    validate_image(img_bgr, size=size)
    out = remove_image_overlays(img_bgr) if clean_overlays else img_bgr
    out = resize_image(out, size=size)
    out = apply_clahe(out)
    out = apply_bilateral(out)
    return out


__all__ = [
    "preprocess_pipeline",
    "remove_white_overlays",
    "remove_black_overlays",
    "remove_image_overlays",
    "resize_image",
    "apply_clahe",
    "apply_bilateral",
    "validate_image",
]

