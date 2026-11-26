"""Reusable feature presets built from composable FeatureStep pipelines."""

import numpy as np

from feature_extraction.config import FeatureConfig, FeatureStep, HoGConfig
from feature_extraction.feature_set import FeatureSet
from preprocessing.preprocess_pipeline import preprocess_pipeline

HOG_HIST_MASKED_FS = FeatureSet(
    FeatureConfig(
        steps=(
            FeatureStep(extractor="hist", source="masked"),
            FeatureStep(extractor="hog", source="masked"),
        )
    )
)

CANONICAL_ONLY_FS = FeatureSet(
    FeatureConfig(
        steps=(
            FeatureStep(
                extractor="hog",
                source="canonical_inner",
                config=HoGConfig(pixels_per_cell=(4, 4)),
                alias="inner_hog",
            ),
            FeatureStep(extractor="digit", source="canonical_digit"),
        )
    )
)

# Original image: raw hist + raw HOG + canonical inner HOG + digit features.
HOG_HIST_CANONICAL_FS = FeatureSet(
    FeatureConfig(
        steps=(
            FeatureStep(extractor="hist", source="raw"),
            FeatureStep(extractor="hog", source="raw"),
            FeatureStep(
                extractor="hog",
                source="canonical_inner",
                config=HoGConfig(pixels_per_cell=(4, 4)),
                alias="inner_hog",
            ),
            FeatureStep(extractor="digit", source="canonical_digit"),
        )
    )
)

# Masked original image: masked hist + masked HOG + canonical inner HOG + digit features.
MASKED_HOG_HIST_CANONICAL_FS = FeatureSet(
    FeatureConfig(
        steps=(
            FeatureStep(extractor="hist", source="masked"),
            FeatureStep(extractor="hog", source="masked"),
            FeatureStep(
                extractor="hog",
                source="canonical_inner",
                config=HoGConfig(pixels_per_cell=(4, 4)),
                alias="inner_hog",
            ),
            FeatureStep(extractor="digit", source="canonical_digit"),
        )
    )
)

# Cropped image: hist + HOG on the canonical sign, plus inner HOG + digit features.
CROPPED_HOG_HIST_CANONICAL_FS = FeatureSet(
    FeatureConfig(
        steps=(
            FeatureStep(extractor="hist", source="canonical_sign"),
            FeatureStep(extractor="hog", source="canonical_sign"),
            FeatureStep(
                extractor="hog",
                source="canonical_inner",
                config=HoGConfig(pixels_per_cell=(4, 4)),
                alias="inner_hog",
            ),
            FeatureStep(extractor="digit", source="canonical_digit"),
        )
    )
)


def _zero(feature_set: FeatureSet) -> np.ndarray:
    return np.zeros(len(feature_set), dtype=np.float32)


def _is_blank(bgr) -> bool:
    """Treat missing, empty, or all-zero images as invalid input."""
    return (
        not isinstance(bgr, np.ndarray)
        or bgr.size == 0
        or not np.any(bgr)
    )


def hog_hist_masked(bgr: np.ndarray) -> np.ndarray:
    """Masked color histogram + HOG on the raw image."""
    try:
        if _is_blank(bgr):
            return _zero(HOG_HIST_MASKED_FS)
        return HOG_HIST_MASKED_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(HOG_HIST_MASKED_FS)


def canonical_only(bgr: np.ndarray) -> np.ndarray:
    """Canonical inner HOG + left-digit structural features."""
    try:
        if _is_blank(bgr):
            return _zero(CANONICAL_ONLY_FS)
        return CANONICAL_ONLY_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(CANONICAL_ONLY_FS)


def hog_hist_canonical(bgr: np.ndarray) -> np.ndarray:
    """Raw hist + raw HOG + canonical inner HOG + digit features."""
    try:
        if _is_blank(bgr):
            return _zero(HOG_HIST_CANONICAL_FS)
        return HOG_HIST_CANONICAL_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(HOG_HIST_CANONICAL_FS)


def masked_hog_hist_canonical(bgr: np.ndarray) -> np.ndarray:
    """Masked hist + masked HOG + canonical inner HOG + digit features."""
    try:
        if _is_blank(bgr):
            return _zero(MASKED_HOG_HIST_CANONICAL_FS)
        return MASKED_HOG_HIST_CANONICAL_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(MASKED_HOG_HIST_CANONICAL_FS)


def cropped_hog_hist_canonical(bgr: np.ndarray) -> np.ndarray:
    """Canonical sign hist + HOG + canonical inner HOG + digit features."""
    try:
        if _is_blank(bgr):
            return _zero(CROPPED_HOG_HIST_CANONICAL_FS)
        return CROPPED_HOG_HIST_CANONICAL_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(CROPPED_HOG_HIST_CANONICAL_FS)
