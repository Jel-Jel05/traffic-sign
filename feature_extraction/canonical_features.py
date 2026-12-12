"""Reusable feature presets built from composable FeatureStep pipelines."""

import numpy as np

from feature_extraction.config import (
    DEFAULT_CONFIG,
    CanonicalConfig,
    DigitConfig,
    FeatureConfig,
    FeatureStep,
    HistConfig,
    HoGConfig,
)
from feature_extraction.feature_set import FeatureSet
from feature_extraction.implementations.color import (
    CORE_RING_COLOR_DIM,
    SPATIAL_COLOR_DIM,
    core_ring_color_features,
    spatial_color_features,
)
from preprocessing.preprocess_pipeline import (
    preprocess_pipeline,
    restore_acquisition_defects,
    to_bgr_uint8,
)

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

# Shape + canonical branch without raw RGB hist (paired with unenhanced spatial color).
HOG_CANONICAL_NO_HIST_FS = FeatureSet(
    FeatureConfig(
        steps=(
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

HOG_COLOR_CANONICAL_GROUPS: dict[str, slice] = {
    "color": slice(0, SPATIAL_COLOR_DIM),
    **{
        name: slice(sl.start + SPATIAL_COLOR_DIM, sl.stop + SPATIAL_COLOR_DIM)
        for name, sl in HOG_CANONICAL_NO_HIST_FS.feature_groups.items()
    },
}
HOG_COLOR_CANONICAL_DIM: int = SPATIAL_COLOR_DIM + len(HOG_CANONICAL_NO_HIST_FS)

# Pure wiring: unenhanced spatial color + AFaseeh's cleaned canonical inner/digit/left-digit branch.
CLEAN_CANONICAL_NO_HIST_FS = FeatureSet(
    FeatureConfig(
        canonical=CanonicalConfig(
            inner_mask_ratio=0.78,
            drop_border_components=True,
        ),
        digit=DigitConfig(use_skeleton=True),
        steps=(
            FeatureStep(extractor="hog", source="raw"),
            FeatureStep(
                extractor="hog",
                source="canonical_inner",
                config=HoGConfig(pixels_per_cell=(4, 4)),
                alias="inner_hog",
            ),
            FeatureStep(extractor="digit", source="canonical_digit"),
            FeatureStep(
                extractor="hog",
                source="canonical_left_digit",
                config=HoGConfig(pixels_per_cell=(8, 8)),
                alias="left_digit_hog",
            ),
        ),
    )
)

CLEAN_HOG_COLOR_CANONICAL_GROUPS: dict[str, slice] = {
    "color": slice(0, SPATIAL_COLOR_DIM),
    **{
        name: slice(sl.start + SPATIAL_COLOR_DIM, sl.stop + SPATIAL_COLOR_DIM)
        for name, sl in CLEAN_CANONICAL_NO_HIST_FS.feature_groups.items()
    },
}
CLEAN_HOG_COLOR_CANONICAL_DIM: int = SPATIAL_COLOR_DIM + len(CLEAN_CANONICAL_NO_HIST_FS)

_COLOR_AND_CORE_DIM: int = SPATIAL_COLOR_DIM + CORE_RING_COLOR_DIM
CLEAN_HOG_COLOR_CORE_CANONICAL_GROUPS: dict[str, slice] = {
    "color": slice(0, SPATIAL_COLOR_DIM),
    "core_color": slice(SPATIAL_COLOR_DIM, _COLOR_AND_CORE_DIM),
    **{
        name: slice(sl.start + _COLOR_AND_CORE_DIM, sl.stop + _COLOR_AND_CORE_DIM)
        for name, sl in CLEAN_CANONICAL_NO_HIST_FS.feature_groups.items()
    },
}
CLEAN_HOG_COLOR_CORE_CANONICAL_DIM: int = _COLOR_AND_CORE_DIM + len(CLEAN_CANONICAL_NO_HIST_FS)

# v2: adds whole-pictogram structural features on canonical_inner_binary (108 dims).
CLEAN_CANONICAL_V2_NO_HIST_FS = FeatureSet(
    FeatureConfig(
        canonical=CanonicalConfig(
            inner_mask_ratio=0.78,
            drop_border_components=True,
        ),
        digit=DigitConfig(use_skeleton=True),
        steps=(
            FeatureStep(extractor="hog", source="raw"),
            FeatureStep(
                extractor="hog",
                source="canonical_inner",
                config=HoGConfig(pixels_per_cell=(4, 4)),
                alias="inner_hog",
            ),
            FeatureStep(extractor="digit", source="canonical_digit"),
            FeatureStep(
                extractor="hog",
                source="canonical_left_digit",
                config=HoGConfig(pixels_per_cell=(8, 8)),
                alias="left_digit_hog",
            ),
            FeatureStep(
                extractor="digit",
                source="canonical_inner_binary",
                alias="inner_struct",
            ),
        ),
    )
)

CLEAN_HOG_COLOR_CANONICAL_V2_GROUPS: dict[str, slice] = {
    "color": slice(0, SPATIAL_COLOR_DIM),
    **{
        name: slice(sl.start + SPATIAL_COLOR_DIM, sl.stop + SPATIAL_COLOR_DIM)
        for name, sl in CLEAN_CANONICAL_V2_NO_HIST_FS.feature_groups.items()
    },
}
CLEAN_HOG_COLOR_CANONICAL_V2_DIM: int = (
    SPATIAL_COLOR_DIM + len(CLEAN_CANONICAL_V2_NO_HIST_FS)
)

# Combined Phase-2 preset: unenhanced spatial color + post-preprocess core_color + v2 canonical/inner_struct.
CLEAN_HOG_COLOR_CORE_CANONICAL_V2_GROUPS: dict[str, slice] = {
    "color": slice(0, SPATIAL_COLOR_DIM),
    "core_color": slice(SPATIAL_COLOR_DIM, _COLOR_AND_CORE_DIM),
    **{
        name: slice(sl.start + _COLOR_AND_CORE_DIM, sl.stop + _COLOR_AND_CORE_DIM)
        for name, sl in CLEAN_CANONICAL_V2_NO_HIST_FS.feature_groups.items()
    },
}
CLEAN_HOG_COLOR_CORE_CANONICAL_V2_DIM: int = (
    _COLOR_AND_CORE_DIM + len(CLEAN_CANONICAL_V2_NO_HIST_FS)
)

# Color hist + canonical inner HOG + digit features (no 8,100-dim outer HOG).
INNER_HOG_HIST_CANONICAL_FS = FeatureSet(
    FeatureConfig(
        steps=(
            FeatureStep(extractor="hist", source="raw"),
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

_CLEAN_BASE_STEPS = (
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

_LEFT_DIGIT_HOG_STEP = FeatureStep(
    extractor="hog",
    source="canonical_left_digit",
    config=HoGConfig(pixels_per_cell=(8, 8)),
    alias="left_digit_hog",
)
_INNER_LBP_STEP = FeatureStep(extractor="lbp", source="canonical_inner")
_INNER_GABOR_STEP = FeatureStep(extractor="gabor", source="canonical_inner")


def _clean_feature_set(*extra_steps: FeatureStep) -> FeatureSet:
    return FeatureSet(
        FeatureConfig(
            hist=HistConfig(norm="l2"),
            canonical=CanonicalConfig(
                inner_mask_ratio=0.78,
                drop_border_components=True,
            ),
            digit=DigitConfig(use_skeleton=True),
            steps=_CLEAN_BASE_STEPS + extra_steps,
        )
    )


# L2-norm raw hist + raw HOG + cleaned canonical inner HOG + skeleton digit features.
CLEAN_HOG_HIST_CANONICAL_FS = _clean_feature_set()
CLEAN_PLUS_DIGIT_HOG_FS = _clean_feature_set(_LEFT_DIGIT_HOG_STEP)
CLEAN_PLUS_LBP_FS = _clean_feature_set(_INNER_LBP_STEP)
CLEAN_PLUS_GABOR_FS = _clean_feature_set(_INNER_GABOR_STEP)
CLEAN_PLUS_ALL3_FS = _clean_feature_set(
    _LEFT_DIGIT_HOG_STEP, _INNER_LBP_STEP, _INNER_GABOR_STEP
)

_PRESET_FEATURE_SETS: dict[str, FeatureSet] = {
    "hog_hist_masked": HOG_HIST_MASKED_FS,
    "canonical_only": CANONICAL_ONLY_FS,
    "inner_hog_hist_canonical": INNER_HOG_HIST_CANONICAL_FS,
    "hog_hist_canonical": HOG_HIST_CANONICAL_FS,
    "cropped_hog_hist_canonical": CROPPED_HOG_HIST_CANONICAL_FS,
    "masked_hog_hist_canonical": MASKED_HOG_HIST_CANONICAL_FS,
    "clean_hog_hist_canonical": CLEAN_HOG_HIST_CANONICAL_FS,
    "clean_plus_digit_hog": CLEAN_PLUS_DIGIT_HOG_FS,
    "clean_plus_lbp": CLEAN_PLUS_LBP_FS,
    "clean_plus_gabor": CLEAN_PLUS_GABOR_FS,
    "clean_plus_all3": CLEAN_PLUS_ALL3_FS,
}
_DEFAULT_FS: FeatureSet | None = None


def get_feature_blocks(feature: str) -> list[tuple[str, slice]] | None:
    """Return ``[(block_name, slice), ...]`` for a feature preset, or ``None`` for ``'dummy'``."""
    global _DEFAULT_FS
    if feature == "dummy":
        return None
    if feature == "hog_color_canonical":
        return list(HOG_COLOR_CANONICAL_GROUPS.items())
    if feature == "clean_hog_color_canonical":
        return list(CLEAN_HOG_COLOR_CANONICAL_GROUPS.items())
    if feature == "clean_hog_color_core_canonical":
        return list(CLEAN_HOG_COLOR_CORE_CANONICAL_GROUPS.items())
    if feature == "clean_hog_color_canonical_v2":
        return list(CLEAN_HOG_COLOR_CANONICAL_V2_GROUPS.items())
    if feature == "clean_hog_color_core_canonical_v2":
        return list(CLEAN_HOG_COLOR_CORE_CANONICAL_V2_GROUPS.items())
    if feature in ("hog_hist", "hog_hist_clean"):
        if _DEFAULT_FS is None:
            _DEFAULT_FS = FeatureSet(DEFAULT_CONFIG)
        return list(_DEFAULT_FS.feature_groups.items())
    if feature in _PRESET_FEATURE_SETS:
        return list(_PRESET_FEATURE_SETS[feature].feature_groups.items())
    raise ValueError(f"Unknown feature preset {feature!r}")


def inner_hog_hist_canonical(bgr: np.ndarray) -> np.ndarray:
    """Raw hist + canonical inner HOG + digit features (4,523 dims)."""
    try:
        if _is_blank(bgr):
            return _zero(INNER_HOG_HIST_CANONICAL_FS)
        return INNER_HOG_HIST_CANONICAL_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(INNER_HOG_HIST_CANONICAL_FS)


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


def hog_color_canonical(bgr: np.ndarray) -> np.ndarray:
    """Unenhanced spatial chromatic color + raw HOG + canonical inner HOG + digit features."""
    if _is_blank(bgr):
        return np.zeros(HOG_COLOR_CANONICAL_DIM, dtype=np.float32)
    color = spatial_color_features(bgr)
    shape = HOG_CANONICAL_NO_HIST_FS.extract_features(preprocess_pipeline(bgr))
    return np.concatenate([color, shape]).astype(np.float32)


def clean_hog_color_canonical(bgr: np.ndarray) -> np.ndarray:
    """Unenhanced spatial color + cleaned canonical inner HOG + skeleton digit + left-digit HOG."""
    if _is_blank(bgr):
        return np.zeros(CLEAN_HOG_COLOR_CANONICAL_DIM, dtype=np.float32)
    restored = restore_acquisition_defects(to_bgr_uint8(bgr))
    color = spatial_color_features(restored)
    shape = CLEAN_CANONICAL_NO_HIST_FS.extract_features(
        preprocess_pipeline(restored, restore_defects=False)
    )
    return np.concatenate([color, shape]).astype(np.float32)


def clean_hog_color_core_canonical(bgr: np.ndarray) -> np.ndarray:
    """Unenhanced spatial color + post-preprocess core-vs-ring color + cleaned canonical HOG/digit."""
    if _is_blank(bgr):
        return np.zeros(CLEAN_HOG_COLOR_CORE_CANONICAL_DIM, dtype=np.float32)
    restored = restore_acquisition_defects(to_bgr_uint8(bgr))
    color = spatial_color_features(restored)
    cleaned = preprocess_pipeline(restored, restore_defects=False)
    core_color = core_ring_color_features(cleaned)
    shape = CLEAN_CANONICAL_NO_HIST_FS.extract_features(cleaned)
    return np.concatenate([color, core_color, shape]).astype(np.float32)


def clean_hog_color_canonical_v2(bgr: np.ndarray) -> np.ndarray:
    """clean_hog_color_canonical + whole-pictogram structural features (inner_struct)."""
    if _is_blank(bgr):
        return np.zeros(CLEAN_HOG_COLOR_CANONICAL_V2_DIM, dtype=np.float32)
    restored = restore_acquisition_defects(to_bgr_uint8(bgr))
    color = spatial_color_features(restored)
    shape = CLEAN_CANONICAL_V2_NO_HIST_FS.extract_features(
        preprocess_pipeline(restored, restore_defects=False)
    )
    return np.concatenate([color, shape]).astype(np.float32)


def clean_hog_color_core_canonical_v2(bgr: np.ndarray) -> np.ndarray:
    """Combined Phase-2 preset: spatial color + core_color + v2 canonical HOG/digit/inner_struct."""
    if _is_blank(bgr):
        return np.zeros(CLEAN_HOG_COLOR_CORE_CANONICAL_V2_DIM, dtype=np.float32)
    restored = restore_acquisition_defects(to_bgr_uint8(bgr))
    color = spatial_color_features(restored)
    cleaned = preprocess_pipeline(restored, restore_defects=False)
    core_color = core_ring_color_features(cleaned)
    shape = CLEAN_CANONICAL_V2_NO_HIST_FS.extract_features(cleaned)
    return np.concatenate([color, core_color, shape]).astype(np.float32)


def clean_hog_hist_canonical(bgr: np.ndarray) -> np.ndarray:
    """L2-norm raw hist + raw HOG + cleaned canonical inner HOG + skeleton digit features."""
    try:
        if _is_blank(bgr):
            return _zero(CLEAN_HOG_HIST_CANONICAL_FS)
        return CLEAN_HOG_HIST_CANONICAL_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(CLEAN_HOG_HIST_CANONICAL_FS)


def clean_plus_digit_hog(bgr: np.ndarray) -> np.ndarray:
    """clean_hog_hist_canonical + left-digit HOG (324 dims)."""
    try:
        if _is_blank(bgr):
            return _zero(CLEAN_PLUS_DIGIT_HOG_FS)
        return CLEAN_PLUS_DIGIT_HOG_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(CLEAN_PLUS_DIGIT_HOG_FS)


def clean_plus_lbp(bgr: np.ndarray) -> np.ndarray:
    """clean_hog_hist_canonical + canonical-inner uniform LBP (160 dims)."""
    try:
        if _is_blank(bgr):
            return _zero(CLEAN_PLUS_LBP_FS)
        return CLEAN_PLUS_LBP_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(CLEAN_PLUS_LBP_FS)


def clean_plus_gabor(bgr: np.ndarray) -> np.ndarray:
    """clean_hog_hist_canonical + canonical-inner Gabor filter bank (144 dims)."""
    try:
        if _is_blank(bgr):
            return _zero(CLEAN_PLUS_GABOR_FS)
        return CLEAN_PLUS_GABOR_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(CLEAN_PLUS_GABOR_FS)


def clean_plus_all3(bgr: np.ndarray) -> np.ndarray:
    """clean_hog_hist_canonical + left-digit HOG + uniform LBP + Gabor."""
    try:
        if _is_blank(bgr):
            return _zero(CLEAN_PLUS_ALL3_FS)
        return CLEAN_PLUS_ALL3_FS.extract_features(preprocess_pipeline(bgr))
    except Exception:
        return _zero(CLEAN_PLUS_ALL3_FS)
