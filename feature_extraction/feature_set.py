from typing import Any, Callable, Sequence

import numpy as np

from traffic_sign.feature_extraction.config import CROP_SIZE, DEFAULT_CONFIG, FeatureConfig
from traffic_sign.feature_extraction.implementations.histogram import hist_features
from traffic_sign.feature_extraction.implementations.hog import hog_features

# name -> function(crop, cfg, mask=None) -> 1D float32 array.
# The name must match the field name on FeatureConfig ("hog" -> config.hog).
EXTRACTORS: dict[str, Callable[[np.ndarray, Any, np.ndarray | None], np.ndarray]] = {
    "hist": hist_features,
    "hog": hog_features,
}


class FeatureSet:
    """Build once, then reuse for every image."""
    def __init__(self, config: FeatureConfig = DEFAULT_CONFIG) -> None:
        for name in config.enabled:
            if name not in EXTRACTORS:
                raise ValueError(f"Unknown feature '{name}'. Available: {list(EXTRACTORS)}")
            if not hasattr(config, name):
                raise ValueError(f"FeatureConfig has no field '{name}'")
        self.config = config
        self.feature_groups: dict[str, slice] = self._measure_groups()
        self._length: int = max((s.stop for s in self.feature_groups.values()), default=0)

    def __len__(self) -> int:
        """Length of the full feature vector."""
        return self._length

    def extract_features(self, crop: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """One crop -> 1D float32 vector of features.
        
        Args:
            crop: uint8 (H, W, 3) BGR image crop.
            mask: optional uint8 (H, W) binary mask where non-zero values indicate
                  which pixels to include in feature extraction. If None, all pixels are used.
        
        Returns:
            1D float32 vector of concatenated features from all enabled families.
        """
        self._check_crop(crop)
        parts = [
            EXTRACTORS[name](crop, getattr(self.config, name), mask=mask)
            for name in self.config.enabled
        ]
        return np.concatenate(parts).astype(np.float32)

    def extract_features_batch(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """N crops -> (N, len(self)) float32 matrix of features."""
        if len(crops) == 0:
            return np.empty((0, len(self)), dtype=np.float32)
        return np.stack([self.extract_features(c) for c in crops])

    def _measure_groups(self) -> dict[str, slice]:
        """Run each extractor once on a blank crop to find where its group sits in the final feature vector."""
        blank = np.zeros((*CROP_SIZE, 3), dtype=np.uint8)
        feature_groups: dict[str, slice] = {}
        start = 0
        for name in self.config.enabled:
            n = EXTRACTORS[name](blank, getattr(self.config, name), mask=None).shape[0]
            feature_groups[name] = slice(start, start + n)
            start += n
        return feature_groups

    @staticmethod
    def _check_crop(crop: np.ndarray) -> None:
        """Check that the crop is uint8 (H, W, 3) BGR."""
        if crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError(
                f"Expected uint8 crop of shape (H, W, 3), got {crop.dtype} {crop.shape}"
            )