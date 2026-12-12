from typing import Any, Callable, Sequence

import cv2
import numpy as np

from feature_extraction.canonical import CanonicalResult, normalize_sign
from feature_extraction.config import (
    CROP_SIZE,
    DEFAULT_CONFIG,
    CanonicalConfig,
    FeatureConfig,
    FeatureStep,
)
from feature_extraction.implementations.digit import digit_features
from feature_extraction.implementations.gabor import gabor_features
from feature_extraction.implementations.histogram import hist_features
from feature_extraction.implementations.hog import hog_features
from feature_extraction.implementations.lbp import lbp_features
from preprocessing.preprocess import preprocess
from segmentation.segment import SegResult, segment

# name -> function(crop, cfg, mask=None) -> 1D float32 array.
# The name must match the field name on FeatureConfig ("hog" -> config.hog).
EXTRACTORS: dict[str, Callable[[np.ndarray, Any, np.ndarray | None], np.ndarray]] = {
    "hist": hist_features,
    "hog": hog_features,
    "digit": digit_features,
    "lbp": lbp_features,
    "gabor": gabor_features,
}

VALID_SOURCES: frozenset[str] = frozenset({
    "raw",
    "masked",
    "canonical_sign",
    "canonical_inner",
    "canonical_digit",
    "canonical_left_digit",
    "canonical_inner_binary",
})

StepSpec = tuple[
    FeatureStep,
    Callable[[np.ndarray, Any, np.ndarray | None], np.ndarray],
    Any,
    str,
]


class ImageContext:
    """Lazily compute segmentation and canonical outputs for one image."""

    def __init__(self, raw_bgr: np.ndarray, canonical_cfg: CanonicalConfig) -> None:
        self.raw_bgr = raw_bgr
        self._canonical_cfg = canonical_cfg
        self._seg: SegResult | None = None
        self._canonical: CanonicalResult | None = None

    @property
    def seg(self) -> SegResult:
        """Segmentation result, computed once on first access."""
        if self._seg is None:
            self._seg = segment(preprocess(self.raw_bgr))
        return self._seg

    @property
    def canonical(self) -> CanonicalResult:
        """Canonical sign/inner/digit outputs, computed once on first access."""
        if self._canonical is None:
            self._canonical = normalize_sign(
                self.raw_bgr, self.seg, self._canonical_cfg
            )
        return self._canonical

    def resolve(
        self,
        source: str,
        override_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return the (crop, mask) pair for one feature source."""
        if source == "raw":
            return self.raw_bgr, override_mask
        if source == "masked":
            mask = override_mask if override_mask is not None else self.seg.G
            return self.raw_bgr, mask
        if source == "canonical_sign":
            canonical = self.canonical
            return canonical.sign, canonical.sign_mask
        if source == "canonical_inner":
            canonical = self.canonical
            return (
                cv2.cvtColor(canonical.inner, cv2.COLOR_GRAY2BGR),
                canonical.inner_mask,
            )
        if source == "canonical_digit":
            canonical = self.canonical
            return canonical.left_digit, canonical.inner_binary
        if source == "canonical_left_digit":
            canonical = self.canonical
            digit_u8 = ((canonical.left_digit > 0).astype(np.uint8) * 255)
            return cv2.cvtColor(digit_u8, cv2.COLOR_GRAY2BGR), None
        if source == "canonical_inner_binary":
            canonical = self.canonical
            return canonical.inner_binary, None
        raise ValueError(
            f"Unknown feature source '{source}'. "
            f"Available: {sorted(VALID_SOURCES)}"
        )


class FeatureSet:
    """Build once, then reuse for every image."""
    def __init__(self, config: FeatureConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.steps = self._resolve_steps(config)
        self._step_specs = self._validate_steps(config, self.steps)
        self.feature_groups: dict[str, slice] = self._measure_groups()
        self._length: int = max((s.stop for s in self.feature_groups.values()), default=0)

    @staticmethod
    def _resolve_steps(config: FeatureConfig) -> tuple[FeatureStep, ...]:
        """Use explicit steps when configured, otherwise raw steps from enabled."""
        if config.steps is not None:
            return tuple(
                FeatureStep.from_dict(step) if isinstance(step, dict) else step
                for step in config.steps
            )
        return tuple(
            FeatureStep(extractor=name, source="raw")
            for name in config.enabled
        )

    @staticmethod
    def _validate_steps(
        config: FeatureConfig,
        steps: tuple[FeatureStep, ...],
    ) -> tuple[StepSpec, ...]:
        """Validate steps and resolve each extractor function and config."""
        specs: list[StepSpec] = []
        seen: set[str] = set()

        for step in steps:
            if step.extractor not in EXTRACTORS:
                raise ValueError(
                    f"Unknown feature '{step.extractor}'. "
                    f"Available: {list(EXTRACTORS)}"
                )
            if step.source not in VALID_SOURCES:
                raise ValueError(
                    f"Unknown source '{step.source}'. "
                    f"Available: {sorted(VALID_SOURCES)}"
                )

            group = step.alias or step.extractor
            if group in seen:
                raise ValueError(
                    f"Duplicate feature group '{group}'. "
                    "Use a unique alias for repeated extractors."
                )
            seen.add(group)

            cfg = step.config
            if cfg is None:
                if not hasattr(config, step.extractor):
                    raise ValueError(
                        f"FeatureConfig has no field '{step.extractor}'"
                    )
                cfg = getattr(config, step.extractor)

            specs.append((step, EXTRACTORS[step.extractor], cfg, group))

        return tuple(specs)

    def __len__(self) -> int:
        """Length of the full feature vector."""
        return self._length

    def extract_features(self, crop: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """One crop -> 1D float32 vector of features.

        Args:
            crop: uint8 (H, W, 3) BGR image crop.
            mask: optional uint8 (H, W) binary mask where non-zero values indicate
                  which pixels to include in feature extraction. If None, all pixels are used.
                  Canonical sources use their own canonical masks and ignore this argument.

        Returns:
            1D float32 vector of concatenated features from all active steps.
        """
        self._check_crop(crop)
        context = ImageContext(crop, self.config.canonical)

        parts = []
        for step, extractor, cfg, _group in self._step_specs:
            step_crop, step_mask = context.resolve(step.source, override_mask=mask)
            parts.append(extractor(step_crop, cfg, mask=step_mask))

        if not parts:
            return np.empty((0,), dtype=np.float32)
        return np.concatenate(parts).astype(np.float32)

    def extract_features_batch(
        self,
        crops: Sequence[np.ndarray],
        masks: Sequence[np.ndarray | None] | None = None,
    ) -> np.ndarray:
        """N crops -> (N, len(self)) float32 matrix of features.

        Args:
            crops: sequence of uint8 (H, W, 3) BGR crops.
            masks: optional per-crop masks. If None, every crop uses its default
                   mask behaviour. Length must match ``crops``.
        """
        if len(crops) == 0:
            return np.empty((0, len(self)), dtype=np.float32)

        if masks is None:
            masks = [None] * len(crops)
        elif len(masks) != len(crops):
            raise ValueError(
                f"Expected {len(crops)} masks, got {len(masks)}"
            )

        return np.stack([
            self.extract_features(crop, mask=mask)
            for crop, mask in zip(crops, masks)
        ])

    def _measure_groups(self) -> dict[str, slice]:
        """Run each step once on a blank context to find its slice in the final vector."""
        blank = ImageContext(
            np.zeros((*CROP_SIZE, 3), dtype=np.uint8),
            self.config.canonical,
        )
        feature_groups: dict[str, slice] = {}
        start = 0
        for step, extractor, cfg, group in self._step_specs:
            step_crop, step_mask = blank.resolve(step.source)
            n = extractor(step_crop, cfg, mask=step_mask).shape[0]
            feature_groups[group] = slice(start, start + n)
            start += n
        return feature_groups

    @staticmethod
    def _check_crop(crop: np.ndarray) -> None:
        """Check that the crop is uint8 (H, W, 3) BGR."""
        if crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError(
                f"Expected uint8 crop of shape (H, W, 3), got {crop.dtype} {crop.shape}"
            )
