"""THE JSON:

Input/output are BGR uint8. The default only resizes to the shared IMG_SIZE.
See preprocessing.ipynb for measured choices methods are alternatives, not a stack.
"""

import cv2
import numpy as np

try:
    from traffic_sign.common import IMG_SIZE
except ImportError:
    from common import IMG_SIZE

from .black_spots import remove_black_spots
from .configs import (
    BlackSpotConfig,
    DEFAULT_BLACK_SPOT_CONFIG,
    DEFAULT_WHITE_CIRCLE_CONFIG,
    DEFAULT_WHITE_DROP_CONFIG,
    WhiteCircleConfig,
    WhiteDropConfig,
    _fast_median_1d,
    _median_ptp_axis,
    _resolve_config,
)
from .lighting import (
    _apply_lab_lightness_preserving_color,
    _apply_local_gain,
    _clahe,
    _gamma_lut,
    _luma_rec601,
    compress_bright_ceiling,
    enhance_bright_sign,
    enhance_dark_sign,
    standardize_lighting,
)
from .white_circles import (
    _refine_white_layers,
    _select_white_layers,
    remove_white_circles,
)
from .white_drops import remove_white_drops


def _repair_salt_pepper(image):
    """Replace only isolated near-black/white outliers in smooth neighborhoods.

    Work at native resolution: upsampling turns one-pixel impulses into blobs.
    Continuous edges/strokes have mixed neighbors and usually fail this gate;
    an isolated real one-pixel mark remains inherently ambiguous.
    """
    out = image.copy()
    if min(image.shape[:2]) < 3:
        return out
    ring = np.ones((3, 3), np.uint8)
    ring[1, 1] = 0
    low = cv2.erode(image, ring)
    high = cv2.dilate(image, ring)
    median = cv2.medianBlur(image, 3)
    extreme = (image.min(axis=2) >= 245) | (image.max(axis=2) <= 10)
    smooth_neighbors = (high - low).max(axis=2) <= 40
    different = cv2.absdiff(image, median).max(axis=2) >= 60
    mask = extreme & smooth_neighbors & different
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    out[mask] = median[mask]
    return out


def remove_overlays(observed, *, white_config=None, black_config=None, drop_config=None):
    """Remove white circles, bulk white drops, and black spots at original resolution."""
    without_white = remove_white_circles(observed, config=white_config)
    without_drops = remove_white_drops(without_white, config=drop_config)
    return remove_black_spots(without_drops, config=black_config)


def _apply_post_resize_method(out, size, method):
    """Apply post-resize enhancement or filtering option for `preprocess`."""
    if method == "clahe":
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        return _apply_lab_lightness_preserving_color(out, lab, _clahe().apply(lab[:, :, 0]), max_gain=2.2)
    if method == "white_balance":
        means = out.mean(axis=(0, 1))
        gains = np.clip(means.mean() / np.maximum(means, 1.0), 0.8, 1.2)
        return np.clip(out.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    if method == "median":
        return cv2.medianBlur(out, 3)
    if method == "bilateral":
        return cv2.bilateralFilter(out, d=5, sigmaColor=25, sigmaSpace=2)
    if method in ("exposure_gamma", "local_gain"):
        ycc = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        light = ycc[:, :, 0]
        if method == "exposure_gamma":
            level = float(light.mean())
            gamma = 0.75 if level < 60 else 1.25 if level > 180 else 1.0
            if gamma == 1.0:
                return out
            ycc[:, :, 0] = cv2.LUT(light, _gamma_lut(gamma))
        else:
            ycc[:, :, 0] = _apply_local_gain(light, size)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return out


def preprocess(img_bgr, *, size=IMG_SIZE, method="none"):
    """Resize the full crop and optionally apply one treatment.

    method: 'none', 'clahe' (LAB L), 'white_balance' (bounded gray-world),
    'median' (3x3), 'exposure_gamma', 'local_gain', 'bilateral', 'salt_pepper',
    'median_native', 'white_circles', 'black_spots', or 'overlay_cleanup'.
    Salt/pepper repair, native median, and overlay removal run BEFORE resize;
    other treatments follow resize. See the notebook for measured results.
    Input pixels are never modified. Invalid inputs raise
    ValueError; image decoding and unreadable-file handling belong to the caller.
    """
    if (not isinstance(img_bgr, np.ndarray) or img_bgr.dtype != np.uint8
            or img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.size == 0):
        raise ValueError("Expected a nonempty HxWx3 BGR uint8 image.")
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("size must be a positive integer.")
    if method not in ("none", "clahe", "white_balance", "median",
                      "exposure_gamma", "local_gain", "bilateral", "salt_pepper",
                      "median_native", "white_circles", "black_spots", "overlay_cleanup"):
        raise ValueError(f"Unknown preprocessing method: {method!r}")

    native_ops = {
        "salt_pepper": _repair_salt_pepper,
        "median_native": lambda im: cv2.medianBlur(im, 3),
        "white_circles": remove_white_circles,
        "black_spots": remove_black_spots,
        "overlay_cleanup": remove_overlays,
    }
    if method in native_ops:
        img_bgr = native_ops[method](img_bgr)

    height, width = img_bgr.shape[:2]
    if (height, width) == (size, size):
        out = img_bgr.copy()
    else:
        interp = cv2.INTER_AREA if (height >= size and width >= size) else cv2.INTER_LINEAR
        out = cv2.resize(img_bgr, (size, size), interpolation=interp)

    return _apply_post_resize_method(out, size, method)


__all__ = [
    "WhiteCircleConfig",
    "BlackSpotConfig",
    "WhiteDropConfig",
    "DEFAULT_WHITE_CIRCLE_CONFIG",
    "DEFAULT_BLACK_SPOT_CONFIG",
    "DEFAULT_WHITE_DROP_CONFIG",
    "remove_white_circles",
    "remove_black_spots",
    "remove_white_drops",
    "remove_overlays",
    "standardize_lighting",
    "compress_bright_ceiling",
    "enhance_dark_sign",
    "enhance_bright_sign",
    "preprocess",
]
