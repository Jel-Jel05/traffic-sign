import numpy as np
from traffic_sign.feature_extraction.config import HistConfig


def hist_features(crop: np.ndarray, cfg: HistConfig, mask: np.ndarray | None = None) -> np.ndarray:
    """Compute a color histogram feature vector for a single crop.

    Args:
        crop: uint8 (H, W, 3) BGR image.
        cfg: Histogram configuration.
        mask: optional uint8 (H, W) binary mask. Pixels where the mask is non-zero
              are counted in the histogram; all other pixels are ignored. If None,
              every pixel in the crop is used.
    Returns:
        1D float32 vector of concatenated histograms.
    """
    # Convert to the requested color space.
    if cfg.color_space == "hsv":
        import cv2
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    elif cfg.color_space == "lab":
        import cv2
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)
    elif cfg.color_space == "rgb":
        crop = crop[..., ::-1]  # BGR -> RGB
    else:
        raise ValueError(f"Unknown color space '{cfg.color_space}'")

    # Build a boolean mask of pixels to include.
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != crop.shape[:2]:
            raise ValueError(
                f"Mask shape {mask.shape} does not match crop shape {crop.shape[:2]}."
            )
        include = mask != 0
    else:
        include = None

    # Compute the histogram for each channel.
    histograms = []
    for channel in range(3):
        channel_data = crop[..., channel]
        if include is not None:
            channel_data = channel_data[include]
        hist, _ = np.histogram(
            channel_data,
            bins=cfg.bins[channel],
            range=(0, 256),
            density=False,
        )
        histograms.append(hist)
    # Concatenate histograms and normalize.
    feature_vector = np.concatenate(histograms).astype(np.float32)
    if cfg.norm == "l1":
        feature_vector /= np.sum(feature_vector) + 1e-6
    elif cfg.norm == "l2":
        feature_vector /= np.sqrt(np.sum(feature_vector ** 2)) + 1e-6
    elif cfg.norm == "none":
        pass # do not normalize
    else:
        raise ValueError(f"Unknown normalization '{cfg.norm}'")
    return feature_vector

