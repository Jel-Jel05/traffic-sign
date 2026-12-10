"""Team preprocessing pipeline: overlay removal -> lighting -> resize -> CLAHE -> bilateral.

Recommended full pipeline after experimenting:
    from traffic_sign.preprocessing.preprocess_pipeline import preprocess_pipeline

    clean_img = preprocess_pipeline(img_bgr)

    remember we apply removal before anything to not miz the boundaries 
"""

from functools import lru_cache

import cv2
import numpy as np

try:
    from traffic_sign.common import IMG_SIZE
except ImportError:
    from common import IMG_SIZE

from .acquisition_restoration import (
    remove_channel_cast,
    remove_impulse_noise,
    remove_rain_streaks,
    restore_acquisition_defects,
)
from .preprocess import (
    BlackSpotConfig,
    DEFAULT_BLACK_SPOT_CONFIG,
    DEFAULT_WHITE_CIRCLE_CONFIG,
    DEFAULT_WHITE_DROP_CONFIG,
    WhiteCircleConfig,
    WhiteDropConfig,
    _apply_lab_lightness_preserving_color,
    compress_bright_ceiling,
    enhance_bright_sign,
    enhance_dark_sign,
    remove_black_spots,
    remove_white_circles,
    remove_white_drops,
    standardize_lighting,
)


# Reuse one OpenCV CLAHE processor instead of recreating it for every image.
@lru_cache(maxsize=1)
def _clahe():
    """Return a cached 4x4 LAB-lightness CLAHE instance (clipLimit=1.5)."""
    return cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))


# Explain: Single validation gate reused across the pipeline. Ensures `img` is a
# non-empty 2D or 3D numeric numpy array (not bool) and `size` is positive.
def validate_image(img, size=IMG_SIZE):
    """Validate that `img` is a non-empty 2D/3D numeric array and `size` > 0."""
    if (
        not isinstance(img, np.ndarray)
        or img.size == 0
        or img.ndim not in (2, 3)
        or np.issubdtype(img.dtype, np.bool_)
    ):
        raise ValueError("Expected a nonempty 2D or 3D numeric numpy image array.")
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("size must be a positive integer.")


# Explain: Safely converts unexpected image shapes or dtypes (grayscale 2D/1-ch,
# 4-channel BGRA/RGBA alpha, float [0..1] or [0..255], uint16/signed ints, or
# RGB channel order when input_format="rgb") into an HxWx3 BGR uint8 array.
# Note: NumPy RGB vs. BGR cannot be auto-detected, so pass input_format="rgb"
# if the input came from an RGB source such as PIL or matplotlib.
def to_bgr_uint8(img, input_format="bgr"):
    """Convert supported image arrays to HxWx3 BGR uint8 without mutating input."""
    # 1. Validate format and array
    if not isinstance(input_format, str) or input_format.lower() not in ("bgr", "rgb"):
        raise ValueError(f"input_format must be 'bgr' or 'rgb', got {input_format!r}.")
    fmt = input_format.lower()
    validate_image(img)

    # 2. Convert dtype to uint8
    if img.dtype == np.uint8:
        arr = img
    elif np.issubdtype(img.dtype, np.floating):
        arr = np.nan_to_num(img.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        if arr.min() >= 0.0 and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    elif img.dtype == np.uint16:
        arr = (img // 257).astype(np.uint8)
    elif np.issubdtype(img.dtype, np.integer):
        arr = np.clip(img, 0, 255).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported image dtype: {img.dtype!r}.")

    # 3. Convert channels to 3-channel BGR
    if arr.ndim == 2 or arr.shape[2] == 1:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if fmt == "rgb" else arr
    if arr.shape[2] == 4:
        code = cv2.COLOR_RGBA2BGR if fmt == "rgb" else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(arr, code)
    raise ValueError(f"Expected 1, 3, or 4 channels, got {arr.shape[2]}.")


# Explain: Detects translucent white glare circles at native resolution using
# concentric brightness edges and reverses their alpha blend. Pass `config`
# (WhiteCircleConfig/dict) or keyword overrides (e.g., max_inverse_gain=14.0)
# to tune strength/sensitivity without modifying hardcoded defaults.
def remove_white_overlays(img_bgr, *, config=None, **overrides):
    """Remove translucent white circular glare layers at native resolution."""
    return remove_white_circles(img_bgr, config=config, **overrides)


# Explain: Detects semi-transparent dark/black overlay polygons and spots at
# native resolution, fits their darkening factor, and restores underlying pixels.
# Pass `config` (BlackSpotConfig/dict) or keyword overrides to tune strength.
def remove_black_overlays(img_bgr, *, config=None, **overrides):
    """Remove semi-transparent dark/black overlay spots at native resolution."""
    return remove_black_spots(img_bgr, config=config, **overrides)


# Explain: Detects synthetic additive 3x3-blurred bulk white rain/salt drops
# at native resolution and subtracts their gradient-verified streak template
# cleanly without dulling HSV saturation. Pass `config` (WhiteDropConfig/dict)
# or keyword overrides to tune detection without altering hardcoded defaults.
def remove_white_drop_overlays(img_bgr, *, config=None, **overrides):
    """Remove bulk additive white rain/salt drops at native resolution."""
    return remove_white_drops(img_bgr, config=config, **overrides)


# Explain: Runs white-circle removal, bulk white-drop removal, and black-spot
# removal at original resolution before resizing or enhancement alters edges.
def remove_image_overlays(img_bgr, *, white_config=None, black_config=None, drop_config=None):
    """Remove white circles, bulk white drops, and dark spots before resize."""
    without_white = remove_white_overlays(img_bgr, config=white_config)
    without_drops = remove_white_drop_overlays(without_white, config=drop_config)
    return remove_black_overlays(without_drops, config=black_config)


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


# Explain: Converts BGR to LAB and applies 4x4 tiled CLAHE (clipLimit=1.5) on the
# lightness (L) channel only, then transfers brightened luminance with dark-pixel
# chroma protection so dark or clean signs do not become washed out or noisy.
def apply_clahe(img_bgr):
    """Enhance local lightness contrast using LAB-L CLAHE without washing out colors."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    new_l = _clahe().apply(lab[:, :, 0])
    return _apply_lab_lightness_preserving_color(img_bgr, lab, new_l, max_gain=2.2)


# Explain: Applies an edge-preserving bilateral filter (d=5, sigmaColor=25,
# sigmaSpace=2) to smooth grain amplified by overlay reversal and CLAHE while
# keeping sign borders and thin '20'/'30' digit strokes crisp.
def apply_bilateral(img_bgr):
    """Smooth flat-region noise while preserving sign edges and digit strokes."""
    return cv2.bilateralFilter(img_bgr, d=5, sigmaColor=25, sigmaSpace=2)


def _apply_pipeline_lighting(
    out,
    *,
    standardize_light,
    lighting_kwargs,
    enhance_dark,
    dark_gamma,
    dark_clip_limit,
    dark_max_gain,
    dark_threshold,
    enhance_bright,
    bright_threshold,
    bright_floor_threshold,
    bright_max_gain,
    bright_gamma,
):
    """Route Stage 3 lighting between unified `standardize_lighting` and legacy toggles."""
    use_standard = (not enhance_dark and not enhance_bright) if standardize_light is None else standardize_light
    if use_standard:
        return standardize_lighting(out, **(lighting_kwargs or {}))
    if enhance_dark:
        out = enhance_dark_sign(
            out,
            gamma=dark_gamma,
            clip_limit=dark_clip_limit,
            max_gain=dark_max_gain,
            dark_threshold=dark_threshold,
        )
    if enhance_bright:
        out = enhance_bright_sign(
            out,
            bright_threshold=bright_threshold,
            floor_threshold=bright_floor_threshold,
            max_gain=bright_max_gain,
            gamma=bright_gamma,
        )
    return out


# Explain: Main entry point for the whole team. Takes any supported image
# array, validates and normalizes it into HxWx3 BGR uint8 (`input_format="rgb"`
# swaps RGB/RGBA to BGR), and runs the full ordered pipeline:
#   1) validate_image + to_bgr_uint8
#   2) remove_image_overlays (white circles + bulk white drops + black spots)
#   3) photometric lighting standardization (`standardize_lighting` by default,
#      or legacy `enhance_dark` / `enhance_bright` toggles)
#   4) resize_image (square 128x128 by default)
#   5) apply_clahe (color-preserving local lightness contrast recovery)
#   6) compress_bright_ceiling (when standardize_light enabled: softens glaring white sky)
#   7) apply_bilateral (edge-preserving denoising that preserves HSV saturation)
# Returns a new `(size, size, 3)` BGR uint8 image without modifying the input.
def preprocess_pipeline(
    img_bgr,
    *,
    size=IMG_SIZE,
    restore_defects=True,
    clean_overlays=True,
    input_format="bgr",
    white_config=None,
    black_config=None,
    drop_config=None,
    standardize_light=None,
    lighting_kwargs=None,
    enhance_dark=False,
    dark_gamma=0.80,
    dark_clip_limit=0.0,
    dark_max_gain=4.5,
    dark_threshold=50.0,
    enhance_bright=False,
    bright_threshold=185.0,
    bright_floor_threshold=55.0,
    bright_max_gain=3.5,
    bright_gamma=1.15,
):
    """Run the complete preprocessing pipeline on an image array."""
    validate_image(img_bgr, size=size)
    out = to_bgr_uint8(img_bgr, input_format=input_format)
    if restore_defects:
        out = restore_acquisition_defects(out)
    if clean_overlays:
        out = remove_image_overlays(
            out,
            white_config=white_config,
            black_config=black_config,
            drop_config=drop_config,
        )
    out = _apply_pipeline_lighting(
        out,
        standardize_light=standardize_light,
        lighting_kwargs=lighting_kwargs,
        enhance_dark=enhance_dark,
        dark_gamma=dark_gamma,
        dark_clip_limit=dark_clip_limit,
        dark_max_gain=dark_max_gain,
        dark_threshold=dark_threshold,
        enhance_bright=enhance_bright,
        bright_threshold=bright_threshold,
        bright_floor_threshold=bright_floor_threshold,
        bright_max_gain=bright_max_gain,
        bright_gamma=bright_gamma,
    )
    out = resize_image(out, size=size)
    out = apply_clahe(out)
    use_standard = (not enhance_dark and not enhance_bright) if standardize_light is None else standardize_light
    if use_standard:
        out = compress_bright_ceiling(out)
    out = apply_bilateral(out)
    return out


__all__ = [
    "WhiteCircleConfig",
    "BlackSpotConfig",
    "WhiteDropConfig",
    "DEFAULT_WHITE_CIRCLE_CONFIG",
    "DEFAULT_BLACK_SPOT_CONFIG",
    "DEFAULT_WHITE_DROP_CONFIG",
    "preprocess_pipeline",
    "to_bgr_uint8",
    "remove_impulse_noise",
    "remove_rain_streaks",
    "remove_channel_cast",
    "restore_acquisition_defects",
    "remove_white_overlays",
    "remove_black_overlays",
    "remove_white_drop_overlays",
    "remove_image_overlays",
    "standardize_lighting",
    "compress_bright_ceiling",
    "enhance_bright_sign",
    "enhance_dark_sign",
    "resize_image",
    "apply_clahe",
    "apply_bilateral",
    "validate_image",
]

