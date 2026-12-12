"""Illumination-robust spatial chromatic color features on unenhanced BGR crops."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from preprocessing.preprocess_pipeline import resize_image, to_bgr_uint8


@dataclass(frozen=True)
class SpatialColorConfig:
    """Parameters for spatial HSV/LAB chromatic color extraction."""

    size: int = 64
    hue_bins: int = 18
    chroma_thresh: float = 0.08
    center_margin: float = 0.22


DEFAULT_SPATIAL_COLOR_CONFIG = SpatialColorConfig()


def spatial_color_features(
    crop: np.ndarray,
    cfg: SpatialColorConfig = DEFAULT_SPATIAL_COLOR_CONFIG,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract illumination-robust chromatic features over whole, center, and 2x2 grid.

    Intended to run on the *unenhanced* BGR image (before CLAHE/lighting shifts).
    Excludes raw brightness (V/L) to avoid overfitting to dataset lighting shortcuts.
    """
    del mask  # Spatial grid operates on the full unenhanced crop.
    im = resize_image(to_bgr_uint8(crop), size=cfg.size)
    s = cfg.size
    m = int(round(s * cfg.center_margin))
    half = s // 2

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)

    h_ch = hsv[..., 0]
    s_norm = hsv[..., 1].astype(np.float32) / 255.0
    # Chroma = (max - min) / 255 = (S/255) * (V/255): downweights both white glare and dark noise.
    f = im.astype(np.float32)
    c_max = f.max(axis=2)
    c_min = f.min(axis=2)
    chroma_w = (c_max - c_min) / 255.0

    # Illumination-invariant redness / blueness with dark-noise floor (+12).
    rgb_sum = f[..., 0] + f[..., 1] + f[..., 2] + 12.0
    redness = np.clip(np.minimum(f[..., 2] - f[..., 1], f[..., 2] - f[..., 0]) / rgb_sum, 0.0, 1.0)
    blueness = np.clip((f[..., 0] - np.maximum(f[..., 2], f[..., 1])) / rgb_sum, 0.0, 1.0)

    a_norm = (lab[..., 1] - 128.0) / 128.0
    b_norm = (lab[..., 2] - 128.0) / 128.0

    regions = (
        (slice(0, s), slice(0, s)),          # whole
        (slice(m, s - m), slice(m, s - m)),  # center
        (slice(0, half), slice(0, half)),    # top-left
        (slice(0, half), slice(half, s)),    # top-right
        (slice(half, s), slice(0, half)),    # bottom-left
        (slice(half, s), slice(half, s)),    # bottom-right
    )

    parts: list[np.ndarray] = []
    for ry, rx in regions:
        h_hist, _ = np.histogram(
            h_ch[ry, rx],
            bins=cfg.hue_bins,
            range=(0, 180),
            weights=chroma_w[ry, rx],
        )
        h_hist = h_hist.astype(np.float32)
        h_sum = float(h_hist.sum())
        if h_sum > 1e-6:
            h_hist /= h_sum

        a_r, b_r = a_norm[ry, rx], b_norm[ry, rx]
        s_r = s_norm[ry, rx]
        red_r, blue_r = redness[ry, rx], blueness[ry, rx]
        stats = np.array(
            [
                float(a_r.mean()),
                float(a_r.std()),
                float(b_r.mean()),
                float(b_r.std()),
                float(s_r.mean()),
                float(s_r.std()),
                float(red_r.mean()),
                float((red_r > cfg.chroma_thresh).mean()),
                float(blue_r.mean()),
                float((blue_r > cfg.chroma_thresh).mean()),
            ],
            dtype=np.float32,
        )
        parts.append(h_hist)
        parts.append(stats)

    return np.concatenate(parts).astype(np.float32)


SPATIAL_COLOR_DIM = int(spatial_color_features(np.zeros((64, 64, 3), dtype=np.uint8)).shape[0])


@lru_cache(maxsize=4)
def _core_ring_masks(size: int, core_radius: float, ring_inner: float, ring_outer: float):
    """Precompute circular core, left/right core halves, and outer ring masks."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    center = (size - 1) / 2.0
    radius = np.hypot(xx - center, yy - center) / (size / 2.0)
    core = radius <= core_radius
    core_left = core & (xx < center)
    core_right = core & (xx >= center)
    ring = (radius > ring_inner) & (radius <= ring_outer)
    return core, core_left, core_right, ring


def core_ring_color_features(
    crop: np.ndarray,
    *,
    size: int = 64,
    core_radius: float = 0.45,
    ring_inner: float = 0.58,
    ring_outer: float = 0.92,
    chroma_thresh: float = 0.08,
) -> np.ndarray:
    """Extract 16 illumination-invariant core-vs-ring chromatic features (post-preprocess).

    Designed to run on the glare/shadow/lighting-restored crop so solid-color interiors
    (such as Stop's red center vs. white-center signs and No Heavy Trucks' left-only red)
    stay strongly separable even under heavy washout or darkness, without using raw V/L.
    """
    im = resize_image(to_bgr_uint8(crop), size=size)
    core, core_left, core_right, ring = _core_ring_masks(
        size, core_radius, ring_inner, ring_outer
    )

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    f = im.astype(np.float32)

    rgb_sum = f[..., 0] + f[..., 1] + f[..., 2] + 12.0
    redness = np.clip(
        np.minimum(f[..., 2] - f[..., 1], f[..., 2] - f[..., 0]) / rgb_sum, 0.0, 1.0
    )
    blueness = np.clip(
        (f[..., 0] - np.maximum(f[..., 2], f[..., 1])) / rgb_sum, 0.0, 1.0
    )
    a_norm = (lab[..., 1] - 128.0) / 128.0
    b_norm = (lab[..., 2] - 128.0) / 128.0
    s_norm = hsv[..., 1].astype(np.float32) / 255.0

    core_red_m = float(redness[core].mean())
    core_red_f = float((redness[core] > chroma_thresh).mean())
    core_blue_m = float(blueness[core].mean())
    core_blue_f = float((blueness[core] > chroma_thresh).mean())
    ring_red_m = float(redness[ring].mean())
    ring_red_f = float((redness[ring] > chroma_thresh).mean())
    left_red_f = float((redness[core_left] > chroma_thresh).mean())
    right_red_f = float((redness[core_right] > chroma_thresh).mean())

    vec = np.array(
        [
            core_red_m,
            core_red_f,
            core_blue_m,
            core_blue_f,
            float(a_norm[core].mean()),
            float(b_norm[core].mean()),
            float(s_norm[core].mean()),
            float(s_norm[core].std()),
            ring_red_m,
            ring_red_f,
            float(a_norm[ring].mean()),
            core_red_m - ring_red_m,
            core_red_f - ring_red_f,
            left_red_f,
            right_red_f,
            left_red_f - right_red_f,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


CORE_RING_COLOR_DIM = int(
    core_ring_color_features(np.zeros((64, 64, 3), dtype=np.uint8)).shape[0]
)
