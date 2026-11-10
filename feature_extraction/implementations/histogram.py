import numpy as np
from traffic_sign.feature_extraction.config import HistConfig


def hist_features(crop: np.ndarray, cfg: HistConfig) -> np.ndarray:
    """Compute a color histogram feature vector for a single crop.

    Args:
        crop: uint8 (H, W, 3) BGR image.
        cfg: Histogram configuration.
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

    # Compute the histogram for each channel.
    histograms = []
    for channel in range(3):
        hist, _ = np.histogram(
            crop[..., channel],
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

