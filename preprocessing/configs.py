"""Configuration dataclasses and shared statistics helpers for overlay cleanup."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class WhiteCircleConfig:
    """Tunable parameters for translucent white glare circle removal."""

    # --- Restoration strength (controls how aggressively detected circles are inverted) ---
    max_inverse_gain: float = 10.0  # Max brightening/contrast multiplier (1 / T)
    full_removal_fraction_span: float = 0.45  # Lower = hits 100% weight on weaker matches
    max_underflow_risk: float = 0.08  # Allowed fraction of dark pixels before damping
    underflow_floor: float = -10.0  # Negative pixel floor counted as underflow risk
    damping_step: float = 0.8  # Backoff multiplier per damping iteration (0..1]
    min_veil_floor: float = 75.0  # Min background brightness to remove shared white haze
    max_veil_floor: float = 220.0  # Max background brightness to remove shared white haze
    enable_global_veil: bool = False  # Toggle gentle global white-veil removal after circles
    veil_target_black: float = 28.0  # Target dark-pixel floor after gentle veil lift
    max_veil_opacity: float = 0.60  # Upper bound on global white-veil alpha (0..1)
    refine_exact_circle: bool = True  # Snap coarse circles to exact discrete cv2.circle edges
    full_strength_inversion: bool = True  # Invert refined glare layers at full strength (1.0 * damping)
    remove_small_flares: bool = True  # Remove small synthetic r=2 and r=1 '+' white flares

    # --- Detection sensitivity (controls which circles are detected) ---
    min_certainty: float = 0.38  # Min certainty score [0..1] to accept a circle
    min_group_peak_fraction: float = 0.43  # Min boundary support fraction in a group
    max_white_opacity: float = 0.85  # Max translucent white alpha (0..1)
    min_boundary_fraction: float = 0.19  # Min consistent edge pixels around the ring
    max_channel_spread: float = 0.14  # Max B/G/R alpha mismatch across a ring edge
    min_arc_coverage_deg: float = 30.0  # Min angular span (degrees) for circle fit
    max_arc_fit_error: float = 0.60  # Max median pixel fit error for circle arcs
    require_concentric_pair: bool = True  # Require 2+ concentric circles (protects white signs)
    allow_secondary_discs: bool = True  # Accept strong off-center discs when concentric glare exists
    washed_out_floor: float = 90.0  # Allow standalone discs if p5 min-channel >= floor (>=256 disables)

    def __post_init__(self):
        if self.max_inverse_gain <= 0:
            raise ValueError("max_inverse_gain must be > 0.")
        if self.full_removal_fraction_span <= 0:
            raise ValueError("full_removal_fraction_span must be > 0.")
        if self.max_underflow_risk < 0:
            raise ValueError("max_underflow_risk must be >= 0.")
        if not (0 < self.damping_step <= 1):
            raise ValueError("damping_step must be in (0, 1].")
        if not (0 < self.max_white_opacity < 1):
            raise ValueError("max_white_opacity must be in (0, 1).")
        if not (0 <= self.veil_target_black < 255):
            raise ValueError("veil_target_black must be in [0, 255).")
        if not (0 < self.max_veil_opacity < 1):
            raise ValueError("max_veil_opacity must be in (0, 1).")
        if self.washed_out_floor < 0:
            raise ValueError("washed_out_floor must be >= 0.")


@dataclass(frozen=True)
class BlackSpotConfig:
    """Tunable parameters for semi-transparent dark/black overlay removal."""

    # --- Restoration strength (controls how detected shadows are inverted) ---
    full_removal_confidence: float = 0.85  # Retained for config compatibility
    max_brightening_gain: float = 6.0  # Max inverse transmission gain (1 / T)
    restored_min_pixel: float = -10.0  # Lower bound on restored pixels before skipping
    restored_max_pixel: float = 265.0  # Upper bound on restored pixels before skipping
    mask_extension_error: float = 8.0  # Retained for config compatibility
    mask_extension_margin: float = 3.0  # Retained for config compatibility

    # --- Detection sensitivity (controls which dark shadows are detected) ---
    min_interior_confidence: float = 0.55  # Retained for config compatibility
    min_border_confidence: float = 0.75  # Retained for config compatibility
    min_darker_ratio: float = 0.42  # Retained for config compatibility
    min_boundary_fraction: float = 0.36  # Min fraction of boundary matching zero-offset T
    min_fit_support_fraction: float = 0.25  # Retained for config compatibility
    min_transmission: float = 0.17  # Lowest accepted transmission T (0 < T < max_transmission)
    max_transmission: float = 0.47  # Highest accepted transmission T
    min_spot_area_fraction: float = 0.015  # Min candidate shadow area relative to image size
    min_colored_boundary_pairs: int = 6  # Min colored edge pixels (protects black digits on white)
    min_colored_boundary_ratio: float = 0.05  # Min share of colored edge pixels in fit
    scale_for_dark_images: bool = True  # Scale brightness gates on dark crops
    min_potential_jump: float = 0.55  # Min conservative Poisson step jump (p97 - p10)
    min_tv_drop: float = 0.42  # Min relative log-TV reduction along shadow boundary
    max_channel_spread: float = 0.019  # Max B/G/R transmission spread on boundary inliers
    max_brighter_ratio: float = 0.08  # Max fraction of boundary pixels brighter inside
    max_oob_ratio: float = 0.04  # Max fraction of restored pixels exceeding restored_max_pixel

    def __post_init__(self):
        if self.full_removal_confidence <= 0:
            raise ValueError("full_removal_confidence must be > 0.")
        if self.max_brightening_gain <= 0:
            raise ValueError("max_brightening_gain must be > 0.")
        if not (0 < self.min_transmission < self.max_transmission < 0.86):
            raise ValueError("Require 0 < min_transmission < max_transmission < 0.86.")
        if self.min_spot_area_fraction <= 0:
            raise ValueError("min_spot_area_fraction must be > 0.")


DEFAULT_WHITE_CIRCLE_CONFIG = WhiteCircleConfig()
DEFAULT_BLACK_SPOT_CONFIG = BlackSpotConfig()


@dataclass(frozen=True)
class WhiteDropConfig:
    """Tunable parameters for additive 3x3-blurred bulk white drop/salt removal."""

    min_amplitude: float = 155.0  # Min additive drop amplitude A (typical ~195-198)
    max_amplitude: float = 225.0  # Max additive drop amplitude A
    min_drops: int = 2  # Min consistent same-kernel drops required to trigger
    min_pair_score: float = 1.35  # Min summed score when exactly 2 drops match
    detect_min_inlier: float = 0.60  # Min gradient-pair inlier fraction during detection
    detect_max_error_ratio: float = 0.50  # Max residual/original gradient ratio during detection
    peel_min_inlier: float = 0.50  # Min inlier fraction when peeling confirmed template
    peel_max_error_ratio: float = 0.56  # Max error ratio when peeling confirmed template
    amplitude_tolerance: float = 18.0  # Max amplitude spread across drops in Stage 1
    peel_amplitude_tolerance: float = 24.0  # Max amplitude spread during Stage 2 peeling
    max_passes: int = 4  # Iterative peeling passes (handles overlapping drops)
    restore_brightness_factor: float = 0.85  # Undo RandomRain global dim when confirmed drops peeled (1.0 disables)

    def __post_init__(self):
        if self.min_amplitude <= 0 or self.max_amplitude <= self.min_amplitude:
            raise ValueError("Require 0 < min_amplitude < max_amplitude.")
        if self.min_drops < 1:
            raise ValueError("min_drops must be >= 1.")
        if self.max_passes < 1:
            raise ValueError("max_passes must be >= 1.")
        if not (0.5 <= self.restore_brightness_factor <= 1.0):
            raise ValueError("restore_brightness_factor must be in [0.5, 1.0].")


DEFAULT_WHITE_DROP_CONFIG = WhiteDropConfig()


def _resolve_config(config, default, overrides):
    """Merge an optional config dataclass or dict with keyword overrides."""
    if config is None:
        cfg = default
    elif isinstance(config, type(default)):
        cfg = config
    elif isinstance(config, dict):
        cfg = replace(default, **config)
    else:
        raise ValueError(
            f"Expected {type(default).__name__}, dict, or None, got {type(config).__name__}."
        )
    return replace(cfg, **overrides) if overrides else cfg


def _fast_median_1d(arr):
    """Return exact median of a finite numeric array without NaN-check overhead."""
    flat = np.sort(arr.ravel())
    mid = len(flat) >> 1
    return float(flat[mid] if (len(flat) & 1) else 0.5 * (flat[mid - 1] + flat[mid]))


def _median_ptp_axis(arr3, axis=1):
    """Return exact 3-channel (median, peak-to-peak) along the given channel axis."""
    sorted_vals = np.sort(arr3, axis=axis)
    return sorted_vals.take(1, axis=axis), sorted_vals.take(2, axis=axis) - sorted_vals.take(0, axis=axis)
