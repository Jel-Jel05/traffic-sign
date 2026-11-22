import numpy as np
import cv2
from skimage.feature import hog
from traffic_sign.feature_extraction.config import HoGConfig


def hog_features(crop: np.ndarray, cfg: HoGConfig, visualise=False, mask: np.ndarray | None = None) -> np.ndarray:
    """Compute a Histogram of Oriented Gradients (HOG) feature vector for a single crop.

    Args:
        crop: uint8 (H, W, 3) BGR image.
        cfg: HOG configuration.
        mask: optional uint8 (H, W) binary mask. Pixels where the mask is non-zero are kept;
              all others are set to 0 before computing gradients and HOG. If None, the
              full crop is used.
    Returns:
        1D float32 vector of HOG features.
    """
    size = crop.shape[0]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != crop.shape[:2]:
            raise ValueError(
                f"Mask shape {mask.shape} does not match crop shape {crop.shape[:2]}."
            )
        include = mask != 0
        # Zero out the non-sign background so gradients outside the mask carry no signal.
        gray = np.where(include, gray, 0).astype(np.uint8)
    hog_feats = hog(
        gray,
        orientations=cfg.orientations,
        pixels_per_cell=cfg.pixels_per_cell,
        cells_per_block=cfg.cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
        visualize=False,
    )
    return hog_feats

def hog_features_with_visualization(crop: np.ndarray, cfg: HoGConfig, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute a Histogram of Oriented Gradients (HOG) feature vector for a single crop and return the visualization.

    Args:
        crop: uint8 (H, W, 3) BGR image.
        cfg: HOG configuration.
        mask: optional uint8 (H, W) binary mask. Pixels where the mask is non-zero are kept;
              all others are set to 0 before computing gradients and HOG. If None, the
              full crop is used.
    Returns:
        A tuple containing:
        - 1D float32 vector of HOG features.
        - 2D float32 array representing the HOG visualization.
    """
    size = crop.shape[0]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != crop.shape[:2]:
            raise ValueError(
                f"Mask shape {mask.shape} does not match crop shape {crop.shape[:2]}."
            )
        include = mask != 0
        gray = np.where(include, gray, 0).astype(np.uint8)
    hog_feats, visualise_pixels = hog(
        gray,
        orientations=cfg.orientations,
        pixels_per_cell=cfg.pixels_per_cell,
        cells_per_block=cfg.cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
        visualize=True,
    )
    return hog_feats, visualise_pixels