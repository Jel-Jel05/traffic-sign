"""Illumination-robust spatial chromatic color features on unenhanced BGR crops."""

from dataclasses import dataclass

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
