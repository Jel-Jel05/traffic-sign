"""Uniform Local Binary Pattern (LBP) spatial histogram extractor."""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from feature_extraction.config import LBPConfig


def lbp_features(
    crop: np.ndarray,
    cfg: LBPConfig,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a spatial grid of normalized uniform LBP histograms.

    Args:
        crop: uint8 (H, W, 3) BGR or (H, W) grayscale image.
        cfg: LBP configuration.
        mask: optional uint8 (H, W) binary mask; non-zero pixels are included.

    Returns:
        1D float32 vector of length ``grid * grid * (n_points + 2)`` (for uniform LBP).
    """
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = np.asarray(crop, dtype=np.uint8)

    lbp = local_binary_pattern(gray, P=cfg.n_points, R=cfg.radius, method=cfg.method)
    n_bins = int(cfg.n_points) + 2 if cfg.method == "uniform" else int(2 ** cfg.n_points)

    include = None
    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.shape != gray.shape:
            raise ValueError(
                f"Mask shape {mask_arr.shape} does not match crop shape {gray.shape}."
            )
        include = mask_arr != 0

    grid = max(1, int(cfg.grid))
    row_slices = np.array_split(np.arange(gray.shape[0]), grid)
    col_slices = np.array_split(np.arange(gray.shape[1]), grid)

    hists: list[np.ndarray] = []
    for rows in row_slices:
        for cols in col_slices:
            if rows.size == 0 or cols.size == 0:
                hists.append(np.zeros((n_bins,), dtype=np.float32))
                continue
            cell = lbp[np.ix_(rows, cols)]
            if include is not None:
                cell_vals = cell[include[np.ix_(rows, cols)]]
            else:
                cell_vals = cell.ravel()
            if cell_vals.size == 0:
                hists.append(np.zeros((n_bins,), dtype=np.float32))
            else:
                h, _ = np.histogram(cell_vals, bins=n_bins, range=(0, n_bins))
                h = h.astype(np.float32)
                h /= float(h.sum()) + 1e-6
                hists.append(h)

    return np.nan_to_num(
        np.concatenate(hists).astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

