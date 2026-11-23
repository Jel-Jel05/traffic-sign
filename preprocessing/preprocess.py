"""THE JSON:

Input/output are BGR uint8. The default only resizes to the shared IMG_SIZE.
See preprocessing.ipynb for measured choices methods are alternatives, not a stack.
"""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

from traffic_sign.common import IMG_SIZE


@dataclass(frozen=True)
class WhiteCircleConfig:
    """Tunable parameters for translucent white glare circle removal."""

    # --- Restoration strength (controls how aggressively detected circles are inverted) ---
    max_inverse_gain: float = 10.0  # Max brightening/contrast multiplier (1 / T)
    full_removal_fraction_span: float = 0.60  # Lower = hits 100% weight on weaker matches
    max_underflow_risk: float = 0.08  # Allowed fraction of dark pixels before damping
    underflow_floor: float = -10.0  # Negative pixel floor counted as underflow risk
    damping_step: float = 0.8  # Backoff multiplier per damping iteration (0..1]
    min_veil_floor: float = 75.0  # Min background brightness to remove shared white haze
    max_veil_floor: float = 220.0  # Max background brightness to remove shared white haze
    enable_global_veil: bool = True  # Toggle gentle global white-veil removal after circles
    veil_target_black: float = 28.0  # Target dark-pixel floor after gentle veil lift
    max_veil_opacity: float = 0.60  # Upper bound on global white-veil alpha (0..1)
    refine_exact_circle: bool = True  # Snap coarse circles to exact discrete cv2.circle edges
    full_strength_inversion: bool = True  # Invert refined glare layers at full strength (1.0 * damping)
    remove_small_flares: bool = True  # Remove small synthetic r=2 and r=1 '+' white flares

    # --- Detection sensitivity (controls which circles are detected) ---
    min_certainty: float = 0.55  # Min certainty score [0..1] to accept a circle
    min_group_peak_fraction: float = 0.55  # Min boundary support fraction in a group
    max_white_opacity: float = 0.85  # Max translucent white alpha (0..1)
    min_boundary_fraction: float = 0.24  # Min consistent edge pixels around the ring
    max_channel_spread: float = 0.10  # Max B/G/R alpha mismatch across a ring edge
    min_arc_coverage_deg: float = 40.0  # Min angular span (degrees) for circle fit
    max_arc_fit_error: float = 0.5  # Max median pixel fit error for circle arcs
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

    # --- Restoration strength (controls how aggressively detected spots are lifted) ---
    full_removal_confidence: float = 0.85  # Confidence needed for 100% reversal (lower = stronger)
    max_brightening_gain: float = 10.0  # Max inverse transmission gain (1 / T)
    restored_min_pixel: float = -10.0  # Lower bound on restored pixels before skipping
    restored_max_pixel: float = 265.0  # Upper bound on restored pixels before skipping
    mask_extension_error: float = 8.0  # Max pixel error when growing mask along edges
    mask_extension_margin: float = 3.0  # Required margin vs. unmodified exterior palette

    # --- Detection sensitivity (controls which dark spots are detected) ---
    min_interior_confidence: float = 0.55  # Min confidence for spots inside the image
    min_border_confidence: float = 0.75  # Min confidence for spots touching image edges
    min_darker_ratio: float = 0.42  # Min fraction of boundary pixels darker inside
    min_boundary_fraction: float = 0.27  # Min fraction of boundary matching the dark layer
    min_fit_support_fraction: float = 0.25  # Min initial guess support across boundary
    min_transmission: float = 0.07  # Lowest accepted transmission T (0 < T < 0.86)
    min_spot_area_fraction: float = 0.008  # Min candidate spot area relative to image size
    min_colored_boundary_pairs: int = 6  # Min colored edge pixels (protects black digits on white)
    min_colored_boundary_ratio: float = 0.10  # Min share of colored edge pixels in fit
    scale_for_dark_images: bool = True  # Gently scale brightness gates when p95 max-channel < 120

    def __post_init__(self):
        if self.full_removal_confidence <= 0:
            raise ValueError("full_removal_confidence must be > 0.")
        if self.max_brightening_gain <= 0:
            raise ValueError("max_brightening_gain must be > 0.")
        if not (0 < self.min_transmission < 0.86):
            raise ValueError("min_transmission must be in (0, 0.86).")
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

    def __post_init__(self):
        if self.min_amplitude <= 0 or self.max_amplitude <= self.min_amplitude:
            raise ValueError("Require 0 < min_amplitude < max_amplitude.")
        if self.min_drops < 1:
            raise ValueError("min_drops must be >= 1.")
        if self.max_passes < 1:
            raise ValueError("max_passes must be >= 1.")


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


@lru_cache(maxsize=1)
def _clahe():
    # Reuse the histogram processor instead of constructing it for every image. that is a new linrary I found
    # here I used tilegride to adjust the contast locally instead of the whole image as in the evidence analysis  we found 
    # blob of light or dark spots which might make the preprocess worse if not tiled 
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


@lru_cache(maxsize=2)
def _gamma_lut(gamma):
    # here I am using gamma correction same equation as in the lecture to compare it with CLAHE
    return np.rint(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)


def _repair_salt_pepper(image):
    """Replace only isolated near-black/white outliers in smooth neighborhoods.

    Work at native resolution: upsampling turns one-pixel impulses into blobs.
    Continuous edges/strokes have mixed neighbors and usually fail this gate;
    an isolated real one-pixel mark remains inherently ambiguous.
    """
    out = image.copy()
    if min(image.shape[:2]) < 3:
        return out
    ring = np.ones((3, 3), np.uint8)
    ring[1, 1] = 0
    low = cv2.erode(image, ring)
    high = cv2.dilate(image, ring)
    median = cv2.medianBlur(image, 3)
    extreme = (image.min(axis=2) >= 245) | (image.max(axis=2) <= 10)
    smooth_neighbors = (high - low).max(axis=2) <= 40
    different = cv2.absdiff(image, median).max(axis=2) >= 60
    mask = extreme & smooth_neighbors & different
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    out[mask] = median[mask]
    return out


def _fit_circle(points, tolerance=0.7):
    """Fit a circle to a partial contour, discarding poorly fitting points."""
    points = points.astype(np.float64)
    if len(points) < 10:
        return None
    for _ in range(5):
        design = np.column_stack((2 * points[:, 0], 2 * points[:, 1], np.ones(len(points))))
        if np.linalg.matrix_rank(design) < 3:
            return None
        cx, cy, offset = np.linalg.lstsq(design, (points * points).sum(axis=1), rcond=None)[0]
        radius_squared = offset + cx * cx + cy * cy
        if radius_squared <= 0:
            return None
        radius = np.sqrt(radius_squared)
        error = np.abs(np.linalg.norm(points - (cx, cy), axis=1) - radius)
        keep = error <= max(tolerance, np.quantile(error, 0.8))
        if keep.all() or keep.sum() < 10:
            break
        points = points[keep]
    error = np.abs(np.linalg.norm(points - (cx, cy), axis=1) - radius)
    angles = np.sort(np.arctan2(points[:, 1] - cy, points[:, 0] - cx))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    coverage = np.degrees(2 * np.pi - gaps.max())
    if np.median(error) > tolerance:
        return None
    return cx, cy, radius, float(np.median(error)), coverage


def _circle_thresholds(level):
    """Find brightness thresholds between the image's strongest histogram peaks."""
    histogram = np.bincount(level.ravel(), minlength=256).astype(np.float32)
    smooth = cv2.GaussianBlur(histogram[:, None], (1, 7), 1).ravel()
    extended = np.r_[-1, smooth, -1]
    peaks = np.flatnonzero(
        (smooth >= extended[:-2]) & (smooth > extended[2:])
        & (smooth >= max(1, level.size * 0.005))
    )
    selected = []
    for peak in sorted(peaks, key=lambda index: float(smooth[index]), reverse=True):
        if all(abs(int(peak) - other) >= 3 for other in selected):
            selected.append(int(peak))
        if len(selected) == 8:
            break
    selected.sort()
    return [round((a + b) / 2) for a, b in zip(selected, selected[1:]) if b - a >= 3]


def _white_boundary_blend(observed, cx, cy, radius, config=DEFAULT_WHITE_CIRCLE_CONFIG):
    """Estimate white opacity from matching colors just across a circular edge."""
    height, width = observed.shape[:2]
    angles = np.linspace(0, 2 * np.pi, 480, endpoint=False)
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    inside = np.rint((cx, cy) + max(0.5, radius - 1.05) * direction).astype(int)
    outside = np.rint((cx, cy) + (radius + 1.05) * direction).astype(int)
    valid = (
        (inside[:, 0] >= 0) & (inside[:, 0] < width)
        & (inside[:, 1] >= 0) & (inside[:, 1] < height)
        & (outside[:, 0] >= 0) & (outside[:, 0] < width)
        & (outside[:, 1] >= 0) & (outside[:, 1] < height)
    )
    if valid.sum() < 16:
        return None
    pairs = np.unique(np.column_stack((inside[valid], outside[valid])), axis=0)
    inner = observed[pairs[:, 1], pairs[:, 0]].astype(float)
    outer = observed[pairs[:, 3], pairs[:, 2]].astype(float)
    usable = (255 - outer).min(axis=1) > 8
    inner, outer, pairs = inner[usable], outer[usable], pairs[usable]
    if len(inner) < 12:
        return None
    ratio = (inner - outer) / (255 - outer)
    alpha = np.median(ratio, axis=1)
    consistent = (
        (alpha >= 15 / 255) & (alpha < config.max_white_opacity)
        & (np.ptp(ratio, axis=1) < config.max_channel_spread)
        & ((inner - outer).min(axis=1) >= 1)
    )
    if consistent.sum() < 8:
        return None
    bin_top = max(0.901, config.max_white_opacity + 0.051)
    histogram, bins = np.histogram(alpha[consistent], bins=np.arange(0, bin_top, 0.025))
    index = int(np.argmax(histogram))
    mode = (bins[index] + bins[index + 1]) / 2
    cluster = consistent & (np.abs(alpha - mode) < 0.04)
    support = int(cluster.sum())
    fraction = support / len(alpha)
    if support < 10 or fraction < config.min_boundary_fraction:
        return None
    midpoints = (pairs[cluster, :2] + pairs[cluster, 2:]) / 2
    return float(np.median(alpha[cluster])), fraction, support, midpoints


def _detect_white_layers(observed, config=DEFAULT_WHITE_CIRCLE_CONFIG):
    """Find repeated circular edges with consistent white blending."""
    height, width = observed.shape[:2]
    side = min(height, width)
    level = observed.min(axis=2)
    thresholds = np.unique(np.r_[
        _circle_thresholds(level),
        np.percentile(level, np.arange(5, 100, 5)).astype(int),
        np.arange(40, 246, 12),
    ]).astype(int)
    candidates = []
    for threshold in thresholds:
        contours, _ = cv2.findContours(
            (level >= threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
        )
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            points = contour[:, 0, :]
            points = points[
                (points[:, 0] > 0) & (points[:, 0] < width - 1)
                & (points[:, 1] > 0) & (points[:, 1] < height - 1)
            ]
            if len(points) < 12:
                continue
            arcs = [points]
            for length in (12, 20, 32, 48):
                if len(points) > length:
                    arcs.extend(
                        points[start:start + length]
                        for start in range(0, len(points) - length + 1, max(5, length // 3))
                    )
            for arc in arcs:
                fit = _fit_circle(arc)
                if fit is None:
                    continue
                cx, cy, radius, error, coverage = fit
                if not (max(3, side * 0.06) <= radius <= side * 1.7
                        and coverage >= config.min_arc_coverage_deg
                        and error <= config.max_arc_fit_error
                        and -width <= cx <= 2 * width and -height <= cy <= 2 * height):
                    continue
                blend = _white_boundary_blend(observed, cx, cy, radius, config=config)
                if blend is None:
                    continue
                alpha, fraction, support, support_xy = blend
                score = support * (0.5 + fraction) / (1 + error)
                row = dict(cx=cx, cy=cy, radius=radius, alpha=alpha,
                           fraction=fraction, support=support, score=score, points=support_xy)
                duplicate = next((prior for prior in candidates
                                  if np.hypot(cx - prior['cx'], cy - prior['cy']) < 1.7
                                  and abs(radius - prior['radius']) < 1.3), None)
                if duplicate is None:
                    candidates.append(row)
                elif score > duplicate['score']:
                    duplicate.update(row)

    groups = []
    for row in sorted(candidates, key=lambda item: item['score'], reverse=True):
        group = next((group for group in groups if np.hypot(
            row['cx'] - np.median([item['cx'] for item in group]),
            row['cy'] - np.median([item['cy'] for item in group]),
        ) < max(1.5, side * 0.055)), None)
        if group is None:
            groups.append([row])
        elif all(abs(row['radius'] - item['radius']) > max(1.5, side * 0.035) for item in group):
            group.append(row)

    accepted = []
    min_group_size = 2 if config.require_concentric_pair else 1
    for group in groups:
        if len(group) < min_group_size or max(row['fraction'] for row in group) <= config.min_group_peak_fraction:
            continue
        cx = np.median([row['cx'] for row in group])
        cy = np.median([row['cy'] for row in group])
        for row in group:
            best = row.copy()
            best_score = -1
            for x in range(round(cx) - 1, round(cx) + 2):
                for y in range(round(cy) - 1, round(cy) + 2):
                    for radius in range(max(3, round(row['radius']) - 1), round(row['radius']) + 2):
                        # Contours trace the inside edge of rasterized discs.
                        blend = _white_boundary_blend(
                            observed, x, y, max(0.5, radius - 0.35), config=config,
                        )
                        if blend and blend[2] * (0.5 + blend[1]) > best_score:
                            best_score = blend[2] * (0.5 + blend[1])
                            best = dict(row, cx=x, cy=y, radius=radius, alpha=blend[0],
                                        fraction=blend[1], support=blend[2], points=blend[3])
            accepted.append(best)

    # Suppress duplicate physical edges so their opacity is not reversed twice.
    layers = []
    for row in sorted(accepted, key=lambda item: item['score'], reverse=True):
        occupied = np.zeros((height, width), np.uint8)
        for prior in layers:
            if abs(prior['alpha'] - row['alpha']) < 0.065:
                points = np.rint(prior['points']).astype(int)
                occupied[np.clip(points[:, 1], 0, height - 1),
                         np.clip(points[:, 0], 0, width - 1)] = 1
        occupied = cv2.dilate(occupied, np.ones((3, 3), np.uint8))
        points = np.rint(row['points']).astype(int)
        if np.mean(occupied[np.clip(points[:, 1], 0, height - 1),
                            np.clip(points[:, 0], 0, width - 1)]) > 0.40:
            continue
        if all(np.hypot(row['cx'] - prior['cx'], row['cy'] - prior['cy']) > 2
               or abs(row['radius'] - prior['radius']) > 1.5 for prior in layers):
            layers.append(row)
        if len(layers) == 16:
            break
    return layers


def _eval_cv_circle(obs_f, cx, cy, radius, cfg, min_fraction=None):
    """Score an exact integer cv2.circle disc by its 4-connected white boundary pairs."""
    height, width = obs_f.shape[:2]
    mask_u8 = np.zeros((height, width), np.uint8)
    cv2.circle(mask_u8, (int(cx), int(cy)), int(radius), 1, -1)
    mask = mask_u8 > 0
    area = int(mask.sum())
    if area < 9 or area >= height * width - 4:
        return None

    pairs_in, pairs_out = [], []
    for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ys = slice(max(0, -oy), height - max(0, oy))
        xs = slice(max(0, -ox), width - max(0, ox))
        yt = slice(max(0, oy), height - max(0, -oy))
        xt = slice(max(0, ox), width - max(0, -ox))
        edge = mask[ys, xs] & ~mask[yt, xt]
        if edge.any():
            pairs_in.append(obs_f[ys, xs][edge])
            pairs_out.append(obs_f[yt, xt][edge])
    if not pairs_in:
        return None

    pin = np.vstack(pairs_in)
    pout = np.vstack(pairs_out)
    usable = (255.0 - pout).min(axis=1) > 8.0
    if usable.sum() < 10:
        return None
    pin, pout = pin[usable], pout[usable]

    diff = pin - pout
    ratio = diff / (255.0 - pout)
    a = np.median(ratio, axis=1)
    consistent = (
        (a >= 12.0 / 255.0) & (a < cfg.max_white_opacity)
        & (np.ptp(ratio, axis=1) < cfg.max_channel_spread)
        & (diff.min(axis=1) >= 1.0)
    )
    if consistent.sum() < 8:
        return None

    bin_top = max(0.901, cfg.max_white_opacity + 0.051)
    hist, bins = np.histogram(a[consistent], bins=np.arange(0, bin_top, 0.02))
    idx = int(np.argmax(hist))
    mode = 0.5 * (bins[idx] + bins[idx + 1])
    cluster = consistent & (np.abs(a - mode) < 0.035)
    support = int(cluster.sum())
    fraction = support / len(a)
    min_f = cfg.min_boundary_fraction if min_fraction is None else min_fraction
    if support < 10 or fraction < min_f:
        return None

    overshoot = float((diff.min(axis=1) < 0).mean())
    alpha_bgr = np.clip(np.median(ratio[cluster], axis=0), 0.0, cfg.max_white_opacity).astype(np.float32)
    alpha = float(np.median(a[cluster]))
    score = fraction - 1.5 * overshoot + 0.001 * support
    return score, alpha, alpha_bgr, fraction, support, overshoot, mask


def _refine_white_layers(observed, layers, scale, cfg, washed_out):
    """Snap coarse circle candidates onto exact native-res cv2.circle boundaries."""
    obs_f = observed.astype(np.float32)
    height, width = obs_f.shape[:2]
    max_rad = round(max(height, width) * 1.7)
    min_f = min(cfg.min_boundary_fraction, 0.16)
    max_overshoot = 0.22 if washed_out else 0.14
    span = 3 if washed_out else 2
    refined = []

    for row in layers:
        gx = round(row['cx'] / scale)
        gy = round(row['cy'] / scale)
        gr = round(row['radius'] / scale)
        best = None
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for dr in range(-2, 3):
                    r_try = gr + dr
                    if r_try < 3:
                        continue
                    res = _eval_cv_circle(obs_f, gx + dx, gy + dy, r_try, cfg, min_fraction=min_f)
                    if res is not None and (best is None or res[0] > best['score']):
                        best = {
                            'score': res[0], 'cx': gx + dx, 'cy': gy + dy, 'radius': r_try,
                            'alpha': res[1], 'alpha_bgr': res[2], 'fraction': res[3],
                            'support': res[4], 'overshoot': res[5], 'mask': res[6],
                        }
        if best is not None and best['overshoot'] <= max_overshoot:
            refined.append(best)

    # Align nearby circles to confirmed concentric centers (2+ layers sharing (cx, cy)).
    center_counts = Counter((item['cx'], item['cy']) for item in refined)
    strong_centers = [center for center, count in center_counts.items() if count >= 2]
    if strong_centers:
        for i, item in enumerate(refined):
            for scx, scy in strong_centers:
                if (item['cx'], item['cy']) != (scx, scy) and np.hypot(item['cx'] - scx, item['cy'] - scy) <= 4.5:
                    for dr in range(-3, 4):
                        r_try = item['radius'] + dr
                        if r_try < 3:
                            continue
                        res = _eval_cv_circle(obs_f, scx, scy, r_try, cfg, min_fraction=min_f)
                        if res is not None and res[0] > item['score'] and res[5] <= max_overshoot:
                            item = {
                                'score': res[0], 'cx': scx, 'cy': scy, 'radius': r_try,
                                'alpha': res[1], 'alpha_bgr': res[2], 'fraction': res[3],
                                'support': res[4], 'overshoot': res[5], 'mask': res[6],
                            }
                            refined[i] = item

    # Complete missing concentric harmonic rings (e.g., r, 2r, 3r, 4r) at confirmed centers.
    by_center = {}
    for item in refined:
        by_center.setdefault((item['cx'], item['cy']), []).append(item)
    min_harm_frac = 0.26 if washed_out else 0.35
    harmonic_add = []
    for (cx, cy), group in by_center.items():
        radii = sorted(item['radius'] for item in group)
        if len(radii) >= 2:
            diffs = [b - a for a, b in zip(radii, radii[1:]) if b - a >= 5]
            step = min(diffs + [radii[0]]) if diffs else radii[0]
            probe_radii = [k * step for k in range(1, 6)]
        else:
            r0 = radii[0]
            if r0 < 7 or group[0]['fraction'] < 0.35:
                continue
            probe_radii = [r0 // 2, 2 * r0, 3 * r0, 4 * r0]
        existing_r = set(radii)
        for r_try in probe_radii:
            if r_try < 5 or r_try > max_rad or any(abs(r_try - er) <= 2 for er in existing_r):
                continue
            res = _eval_cv_circle(obs_f, cx, cy, r_try, cfg, min_fraction=min_harm_frac)
            if res is not None and res[4] >= 15 and res[5] <= max_overshoot:
                harmonic_add.append({
                    'score': res[0], 'cx': cx, 'cy': cy, 'radius': r_try,
                    'alpha': res[1], 'alpha_bgr': res[2], 'fraction': res[3],
                    'support': res[4], 'overshoot': res[5], 'mask': res[6],
                })
                existing_r.add(r_try)
    refined.extend(harmonic_add)

    # Drop chromatic non-concentric sign-face impostors (e.g., red border vs white face).
    center_counts = Counter((item['cx'], item['cy']) for item in refined)
    clean_refined = []
    for item in refined:
        ab = item['alpha_bgr']
        ratio_min_max = float(ab.min() / max(float(ab.max()), 1e-6))
        if center_counts[(item['cx'], item['cy'])] == 1 and item['fraction'] < 0.85 and ratio_min_max < 0.62:
            continue
        clean_refined.append(item)

    dedup = []
    for item in sorted(clean_refined, key=lambda d: (d['fraction'] - d['overshoot'], d['support']), reverse=True):
        if any(
            np.hypot(item['cx'] - prior['cx'], item['cy'] - prior['cy']) <= 2
            and abs(item['radius'] - prior['radius']) <= 1
            for prior in dedup
        ):
            continue
        dedup.append(item)
    return dedup


def _remove_small_white_flares(img_f, cfg):
    """Remove small r=2 (13px) and r=1 (5px '+' cross) synthetic white flare spots."""
    height, width = img_f.shape[:2]
    out = img_f.copy()
    if min(height, width) < 7:
        return out

    templates = []
    for rad in (2, 1):
        size = 2 * rad + 5
        mid = rad + 2
        disc = np.zeros((size, size), np.uint8)
        cv2.circle(disc, (mid, mid), rad, 1, -1)
        in_pts = np.argwhere(disc > 0) - mid
        pairs = [
            (dy, dx, dy + oy, dx + ox)
            for dy, dx in in_pts
            for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if disc[mid + dy + oy, mid + dx + ox] == 0
        ]
        templates.append((rad, in_pts, pairs))

    for _ in range(3):
        found = []
        for rad, in_pts, pairs in templates:
            min_pairs = 6 if rad == 1 else 12
            min_frac = 0.58 if rad == 1 else 0.70
            for cy in range(rad, height - rad):
                for cx in range(rad, width - rad):
                    pa, ps, pd, p_in_list, p_out_list = [], [], [], [], []
                    for dy, dx, ny, nx in pairs:
                        oy, ox = cy + ny, cx + nx
                        if not (0 <= oy < height and 0 <= ox < width):
                            continue
                        pin = out[cy + dy, cx + dx]
                        pout = out[oy, ox]
                        denom = 255.0 - pout
                        if denom.min() <= 10.0:
                            continue
                        diff = pin - pout
                        ratio = diff / denom
                        pa.append(float(np.median(ratio)))
                        ps.append(float(np.ptp(ratio)))
                        pd.append(float(diff.min()))
                        p_in_list.append(pin)
                        p_out_list.append(pout)
                    if len(pa) < min_pairs:
                        continue
                    pa_arr, ps_arr, pd_arr = np.array(pa), np.array(ps), np.array(pd)
                    ok = (
                        (pa_arr >= 0.08) & (pa_arr <= cfg.max_white_opacity)
                        & (ps_arr < cfg.max_channel_spread + 0.06) & (pd_arr >= 4.0)
                    )
                    if ok.mean() < min_frac:
                        continue
                    hist, bins = np.histogram(pa_arr[ok], bins=np.arange(0, 0.901, 0.04))
                    mode = 0.5 * (bins[int(np.argmax(hist))] + bins[int(np.argmax(hist)) + 1])
                    inliers = ok & (np.abs(pa_arr - mode) < 0.075)
                    if inliers.mean() < min_frac:
                        continue
                    a_med = float(np.median(pa_arr[inliers]))
                    T = 1.0 - a_med
                    ys, xs = cy + in_pts[:, 0], cx + in_pts[:, 1]
                    rest = (out[ys, xs] - 255.0 * a_med) / T
                    if np.any(rest < cfg.underflow_floor):
                        continue
                    pin_arr, pout_arr = np.array(p_in_list), np.array(p_out_list)
                    rest_edge = np.clip((pin_arr - 255.0 * a_med) / T, 0, 255)
                    err_before = float(np.mean(np.abs(pin_arr - pout_arr)))
                    err_after = float(np.mean(np.abs(rest_edge - pout_arr)))
                    if err_after >= err_before * 0.78:
                        continue
                    score = float(inliers.mean()) + (err_before - err_after) / 40.0
                    found.append((score, a_med, in_pts, cy, cx))
        if not found:
            break
        found.sort(key=lambda item: item[0], reverse=True)
        used = np.zeros((height, width), bool)
        applied = 0
        for _, a_med, in_pts, cy, cx in found:
            ys, xs = cy + in_pts[:, 0], cx + in_pts[:, 1]
            if np.any(used[ys, xs]):
                continue
            rest = (out[ys, xs] - 255.0 * a_med) / (1.0 - a_med)
            if np.any(rest < cfg.underflow_floor):
                continue
            out[ys, xs] = np.clip(rest, 0, 255)
            used[ys, xs] = True
            applied += 1
        if applied == 0:
            break
    return out


def _select_white_layers(sample, cfg):
    """Select concentric glare pairs, standalone discs, secondary discs, or washed-out discs."""
    sh, sw = sample.shape[:2]
    side = min(sh, sw)
    p5_min = float(np.percentile(sample.min(axis=2), 5))
    washed_out = cfg.washed_out_floor < 256.0 and p5_min >= cfg.washed_out_floor

    if not cfg.allow_secondary_discs and not washed_out:
        all_layers = _detect_white_layers(sample, config=cfg)
    else:
        min_peak = (
            min(cfg.min_group_peak_fraction, 0.20)
            if washed_out else cfg.min_group_peak_fraction
        )
        cfg_detect = replace(cfg, require_concentric_pair=False, min_group_peak_fraction=min_peak)
        all_layers = _detect_white_layers(sample, config=cfg_detect)

    qualified = [
        row for row in all_layers
        if np.clip((row['fraction'] - 0.25) / cfg.full_removal_fraction_span, 0, 1) >= cfg.min_certainty
    ]
    concentric = [
        row for row in qualified if any(
            other is not row
            and np.hypot(row['cx'] - other['cx'], row['cy'] - other['cy']) <= max(2, side * 0.06)
            and abs(row['radius'] - other['radius']) > 1.5
            and max(row['radius'], other['radius']) >= side * 0.18
            for other in qualified
        )
    ]
    high_conf_solo = (
        [row for row in all_layers if row['fraction'] >= 0.70 and row['support'] >= 40 and row['radius'] >= side * 0.18]
        if cfg.allow_secondary_discs else []
    )

    def _with_secondary(base):
        chosen_ids = {id(row) for row in base}
        selected = list(base)
        for row in all_layers:
            if id(row) in chosen_ids:
                continue
            if (row['fraction'] >= 0.45 and row['support'] >= 35) or (row['fraction'] >= 0.65 and row['support'] >= 20):
                selected.append(row)
        return selected

    if concentric:
        layers = _with_secondary(concentric) if cfg.allow_secondary_discs else list(concentric)
    elif high_conf_solo:
        layers = _with_secondary(high_conf_solo)
    elif not cfg.require_concentric_pair:
        layers = qualified
    elif washed_out:
        layers = [
            row for row in all_layers
            if row['radius'] >= side * 0.22
            and row['support'] >= 18
            and row['fraction'] >= max(cfg.min_boundary_fraction, 0.25)
        ]
    else:
        layers = []
    return layers, washed_out


def remove_white_circles(observed, *, config=None, **overrides):
    """Reverse supported white layers in a BGR uint8 image, without resizing.

    Uses the configurable `WhiteCircleConfig` settings (or keyword overrides).
    Repeated circular edges are required by default; saturated white pixels
    cannot recover lost detail. The input is never modified.
    """
    cfg = _resolve_config(config, DEFAULT_WHITE_CIRCLE_CONFIG, overrides)
    height, width = observed.shape[:2]
    scale = min(1.0, 128 / max(height, width))
    sample = observed if scale == 1 else cv2.resize(
        observed, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    layers, washed_out = _select_white_layers(sample, cfg)
    if not layers:
        return observed.copy()

    T = np.ones((height, width, 3), np.float32)
    confidence = np.zeros((height, width), np.float32)
    union = np.zeros((height, width), bool)
    if cfg.refine_exact_circle:
        refined = _refine_white_layers(observed, layers, scale, cfg, washed_out)
        if not refined:
            return observed.copy()
        if not washed_out and cfg.require_concentric_pair and len(refined) < 2:
            if not any(
                item['fraction'] >= 0.72 and item['overshoot'] <= 0.06 and item['support'] >= 40
                for item in refined
            ):
                return observed.copy()
        for item in refined:
            selected = item['mask']
            T[selected] *= (1.0 - item['alpha_bgr'])[None, :]
            certainty = (
                1.0 if cfg.full_strength_inversion
                else float(np.clip((item['fraction'] - 0.25) / cfg.full_removal_fraction_span, 0, 1))
            )
            confidence[selected] = np.maximum(confidence[selected], certainty)
            union |= selected
    else:
        for row in layers:
            certainty = float(np.clip((row['fraction'] - 0.25) / cfg.full_removal_fraction_span, 0, 1))
            mask = np.zeros((height, width), np.uint8)
            cv2.circle(mask, (round(row['cx'] / scale), round(row['cy'] / scale)),
                       round(row['radius'] / scale), 1, -1)
            selected = mask > 0
            T[selected] *= 1 - row['alpha']
            confidence[selected] = np.maximum(confidence[selected], certainty)
            union |= selected

    # Stage A — white layers: observed = T * original + 255 * (1 - T).
    T = np.maximum(T, 1.0 / cfg.max_inverse_gain)
    alpha = 1 - T
    selected = np.any(alpha > 1e-4, axis=2)
    obs = observed.astype(np.float32)
    damping = 1.0
    for _ in range(10):
        T_d = 1 - alpha * damping
        restored = (obs - 255 * (1 - T_d)) / T_d
        risk = float(np.mean(np.any(restored[selected] < cfg.underflow_floor, axis=1))) if selected.any() else 0
        if risk <= cfg.max_underflow_risk:
            break
        damping *= cfg.damping_step
    T_d = 1 - alpha * damping
    restored = (obs - 255 * (1 - T_d)) / T_d
    possible = (
        np.all(restored >= cfg.underflow_floor, axis=2)
        if cfg.refine_exact_circle else np.ones((height, width), bool)
    )
    restored_clipped = np.clip(restored, 0, 255)
    weight = confidence * damping
    mask = selected & (weight > 0) & possible
    out_f = obs.copy()
    out_f[mask] = obs[mask] * (1 - weight[mask, None]) + restored_clipped[mask] * weight[mask, None]

    # Stage A2 — small synthetic r=2 / r=1 '+' flare spots on confirmed glare images.
    if cfg.remove_small_flares:
        out_f = _remove_small_white_flares(out_f, cfg)

    # Stage B — optional gentle uniform veil lift after circles (prevents rim step edges).
    if cfg.enable_global_veil and (~union).sum() >= max(5, height * width * 0.01):
        floor = float(np.percentile(out_f.min(axis=2), 1))
        if cfg.min_veil_floor <= floor < cfg.max_veil_floor and floor > cfg.veil_target_black + 15.0:
            veil_alpha = min(
                (floor - cfg.veil_target_black) / (255.0 - cfg.veil_target_black),
                cfg.max_veil_opacity,
            )
            T_v = max(1.0 - veil_alpha, 1.0 / cfg.max_inverse_gain)
            out_f = np.clip((out_f - 255.0 * (1.0 - T_v)) / T_v, 0, 255)

    return np.rint(out_f).astype(np.uint8)


def _flat_dark_regions(observed, config=DEFAULT_BLACK_SPOT_CONFIG):
    """Propose flat polygons while protecting thin sign markings."""
    height, width = observed.shape[:2]
    gray = cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY)
    histogram = np.bincount(gray[gray <= 180], minlength=256).astype(float)
    modes = []
    for mode in np.argsort(histogram)[::-1]:
        if histogram[mode] < max(5, gray.size * 0.003):
            break
        if all(abs(int(mode) - other) > 8 for other in modes):
            modes.append(int(mode))
        if len(modes) == 8:
            break
    regions = []
    for mode in modes:
        candidate = (np.abs(gray.astype(float) - mode) <= 4).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
        for label in range(1, count):
            _, _, box_width, box_height, area = stats[label]
            if (not config.min_spot_area_fraction <= area / gray.size <= 0.70
                    or min(box_width, box_height) < min(height, width) * 0.10):
                continue
            region = labels == label
            contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contour = max(contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, max(0.7, perimeter * 0.012), True)[:, 0, :]
            following = np.roll(polygon, -1, axis=0)
            lengths = np.linalg.norm(following - polygon, axis=1)
            border = (
                ((polygon[:, 0] == 0) & (following[:, 0] == 0))
                | ((polygon[:, 0] == width - 1) & (following[:, 0] == width - 1))
                | ((polygon[:, 1] == 0) & (following[:, 1] == 0))
                | ((polygon[:, 1] == height - 1) & (following[:, 1] == height - 1))
            )
            long_edges = (lengths >= max(3, min(height, width) * 0.18)) & ~border
            straight_fraction = lengths[long_edges].sum() / max(1, perimeter)
            distance = cv2.distanceTransform(np.pad(region.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            thickness = distance.max() * 2
            if (long_edges.sum() < 2 or straight_fraction < 0.24
                    or thickness < max(2.5, min(height, width) * 0.06)
                    or np.std(gray[region]) > 5):
                continue
            filled = np.zeros((height, width), np.uint8)
            cv2.drawContours(filled, [contour], -1, 1, -1)
            regions.append((filled.astype(bool), 'flat polygon'))
    return regions


def _connected_dark_regions(observed, config=DEFAULT_BLACK_SPOT_CONFIG):
    """Find irregular dark shapes at several brightness levels."""
    gray = cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    thresholds = np.unique(np.r_[np.arange(12, 181, 12),
                                  np.percentile(gray, np.arange(5, 66, 5)).astype(int)])
    regions = []
    seen = set()
    for threshold in thresholds:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (gray <= threshold).astype(np.uint8), connectivity=8,
        )
        for label in sorted(range(1, count), key=lambda label: -stats[label, cv2.CC_STAT_AREA])[:8]:
            _, _, box_width, box_height, area = stats[label]
            if not (config.min_spot_area_fraction <= area / gray.size <= 0.55
                    and min(box_width, box_height) >= min(height, width) * 0.08):
                continue
            region = labels == label
            distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
            if distance.max() * 2 < max(2.5, min(height, width) * 0.06):
                continue
            fingerprint = np.packbits(region).tobytes()
            if fingerprint not in seen:
                seen.add(fingerprint)
                regions.append((region, 'connected dark shape'))
    return regions


def _dark_region_candidates(observed, config=DEFAULT_BLACK_SPOT_CONFIG):
    """Propose flat, connected, and straight-edged dark regions."""
    height, width = observed.shape[:2]
    side = min(height, width)
    gray = cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 24, 65)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=max(6, round(side * 0.10)),
        minLineLength=max(5, round(side * 0.15)), maxLineGap=max(1, round(side * 0.025)),
    )
    segments = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            a, b = float(y2 - y1), float(x1 - x2)
            length = np.hypot(a, b)
            if not length:
                continue
            normal = np.array([a, b]) / length
            offset = -(a * x1 + b * y1) / length
            if normal[0] < 0:
                normal, offset = -normal, -offset
            if not any(abs(np.dot(normal, prior[0])) > 0.997
                       and abs(offset - prior[1]) < 2 for prior in segments):
                segments.append((normal, offset, float(length)))
        segments = sorted(segments, key=lambda row: -row[2])[:24]
    regions = (
        _flat_dark_regions(observed, config=config)
        + _connected_dark_regions(observed, config=config)
    )
    seen = set()
    edge_support = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
    for triple in combinations(segments, 3):
        points = []
        for left, right in ((0, 1), (1, 2), (2, 0)):
            design = np.array([triple[left][0], triple[right][0]])
            if abs(np.linalg.det(design)) < 0.17:
                break
            point = np.linalg.solve(design, -np.array([triple[left][1], triple[right][1]]))
            if not (-0.3 * width <= point[0] <= 1.3 * width
                    and -0.3 * height <= point[1] <= 1.3 * height):
                break
            points.append(point)
        if len(points) != 3:
            continue
        points = np.asarray(points)
        if np.min(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)) < side * 0.12:
            continue
        polygon = np.rint(points).astype(np.int32)
        mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(mask, polygon, 1)
        boundary = np.zeros((height, width), np.uint8)
        cv2.polylines(boundary, [polygon], True, 1, 1)
        if not boundary.sum() or np.mean(edge_support[boundary > 0]) < 0.60:
            continue
        area = int(mask.sum())
        fingerprint = np.packbits(mask).tobytes()
        if (max(6, height * width * config.min_spot_area_fraction) <= area <= height * width * 0.65
                and fingerprint not in seen):
            seen.add(fingerprint)
            regions.append((mask.astype(bool), 'three straight boundaries'))
    return regions


def _dark_boundary_pairs(observed, mask):
    """Collect neighboring colors from both sides of a proposed dark region."""
    observed = observed.astype(np.float32)
    inside, outside = [], []
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        for offset in (1, 2):
            shift = (dy * offset, dx * offset)
            valid = mask & ~np.roll(mask, shift, (0, 1))
            if dy > 0:
                valid[:dy * offset] = False
            if dy < 0:
                valid[dy * offset:] = False
            if dx > 0:
                valid[:, :dx * offset] = False
            if dx < 0:
                valid[:, dx * offset:] = False
            inside.append(observed[valid])
            outside.append(np.roll(observed, shift, (0, 1))[valid])
    return np.concatenate(inside), np.concatenate(outside)


def _dark_brightness_scale(observed):
    """Scale factor in [0.15, 1.0]: 1.0 on normal crops, lower on very dark crops."""
    p95 = float(np.percentile(observed.max(axis=2), 95))
    return float(np.clip(p95 / 120.0, 0.15, 1.0))


def _fit_dark_layer(observed, mask, config=DEFAULT_BLACK_SPOT_CONFIG):
    """Fit observed = T * original + offset, where offset = alpha * overlay_color."""
    inner, outer = _dark_boundary_pairs(observed, mask)
    if len(inner) < 12:
        return None
    s = _dark_brightness_scale(observed) if config.scale_for_dark_images else 1.0
    darker_inside = np.mean(outer - inner, axis=1) > max(2.5, 10.0 * s)
    if darker_inside.mean() < config.min_darker_ratio:
        return None
    outer_colors, observed_colors = outer[darker_inside], inner[darker_inside]
    centered_outer = outer_colors - outer_colors.mean(axis=1, keepdims=True)
    centered_inner = observed_colors - observed_colors.mean(axis=1, keepdims=True)
    energy = np.sum(centered_outer * centered_outer, axis=1)
    color_transmission = np.sum(centered_outer * centered_inner, axis=1) / np.maximum(energy, 1)
    colored = energy > max(14.0, 150.0 * s * s)
    guesses = list(np.arange(0.10, 0.86, 0.05))
    if config.min_transmission < 0.07:
        guesses = [config.min_transmission] + guesses
    if colored.any():
        histogram, bins = np.histogram(color_transmission[colored], bins=np.arange(0.05, 0.91, 0.025))
        guesses.extend((bins[index] + bins[index + 1]) / 2
                       for index in np.argsort(histogram)[-3:] if histogram[index])
    neutral_tol = max(2.0, 8.0 * s)
    mode_tol = max(1.5, 5.0 * s)
    max_off = max(10.0, 55.0 * s)
    bin_step = max(1.0, 3.0 * s)
    best = None
    for T in guesses:
        offsets = observed_colors - T * outer_colors
        neutral = np.ptp(offsets, axis=1) < neutral_tol
        offset_values = np.median(offsets, axis=1)
        valid = neutral & (offset_values >= -3.0 * s) & (offset_values <= max_off)
        if valid.sum() < 8:
            continue
        histogram, bins = np.histogram(
            offset_values[valid],
            bins=np.arange(-4.0 * s, max_off + bin_step + 1.0, bin_step),
        )
        index = int(np.argmax(histogram))
        mode = (bins[index] + bins[index + 1]) / 2
        good = (
            valid
            & (np.abs(offset_values - mode) < mode_tol)
            & (np.max(np.abs(offsets - mode), axis=1) < neutral_tol)
        )
        support = int(good.sum())
        if best is None or support > best[0]:
            best = (support, T, mode, good)
    if best is None:
        return None
    support, T, offset, good = best
    # A single flat gray transition cannot identify both transmission and offset.
    if (support < 10 or support / len(inner) < config.min_fit_support_fraction
            or np.std(outer_colors[good]) < max(2.5, 12.0 * s)):
        return None
    fit_tol = max(2.0, 7.0 * s)
    for _ in range(2):
        if good.sum() < 4:
            return None
        design = np.column_stack((outer_colors[good].ravel(), np.ones(good.sum() * 3)))
        T, offset = np.linalg.lstsq(design, observed_colors[good].ravel(), rcond=None)[0]
        good = np.max(np.abs(observed_colors - (T * outer_colors + offset)), axis=1) < fit_tol
    if not (config.min_transmission <= T <= 0.86 and -2.0 * s <= offset <= max_off
            and offset / max(0.01, 1 - T) <= max(16.0, 70.0 * s)):
        return None
    fraction = int(good.sum()) / len(inner)
    if fraction < config.min_boundary_fraction:
        return None
    # Gray digits against white can mimic an overlay. Require some supported
    # color variation; the fitted layer can then extend onto neutral material.
    if np.count_nonzero(good & colored) < max(
        config.min_colored_boundary_pairs, good.sum() * config.min_colored_boundary_ratio,
    ):
        return None
    offset, T = max(0.0, float(offset)), float(T)
    restored = (observed[mask].astype(float) - offset) / T
    if np.mean(np.any((restored < -12) | (restored > 267), axis=1)) > 0.12:
        return None
    residual = float(np.median(np.abs(observed_colors[good] - (T * outer_colors[good] + offset))))
    confidence = float(
        np.clip((fraction - 0.15) / 0.50, 0, 1) * np.clip(1 - residual / max(3.5, 12.0 * s), 0.2, 1)
    )
    confidence *= float(np.clip(T / 0.12, 0.35, 1))
    alpha = 1 - T
    return dict(T=T, alpha=alpha, offset=offset, confidence=confidence)


def _fill_enclosed_holes(mask, gray, s):
    """Fill small 4-connected internal dark holes without leaking outward or brightening un-occluded gaps."""
    if not mask.any():
        return mask
    max_hole = max(16, round(int(mask.sum()) * 0.12))
    dark_limit = float(gray[mask].max()) + max(2.5, 5.0 * s)
    inv = (~mask).astype(np.uint8)
    n_c, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = mask.copy()
    adj_kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for c in range(1, n_c):
        if stats[c, cv2.CC_STAT_AREA] > max_hole:
            continue
        comp = lbl == c
        if comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any():
            continue
        fill_px = comp & (gray <= dark_limit)
        if fill_px.sum() == comp.sum():
            out |= comp
        elif fill_px.any():
            adj = cv2.dilate(out.astype(np.uint8), adj_kernel) > 0
            out |= (fill_px & adj)
    return out


def _extend_dark_region(observed, seed, fit, proposals, config=DEFAULT_BLACK_SPOT_CONFIG):
    """Follow the same dark layer across colored and white sign material."""
    s = _dark_brightness_scale(observed) if config.scale_for_dark_images else 1.0
    observed_f = observed.astype(np.float32)
    gray = observed_f.mean(axis=2)
    best = (seed, fit)
    radius = max(2, round(min(seed.shape) * 0.10))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    search = cv2.dilate(seed.astype(np.uint8), kernel).astype(bool)
    matches = []
    for proposal in [mask for mask, _ in proposals] + [search]:
        intersection = int((proposal & seed).sum())
        if (intersection < seed.sum() * 0.75 or proposal.sum() < seed.sum() * 1.1
                or proposal.sum() > seed.sum() * 12):
            continue
        matches.append((intersection / max(1, proposal.sum()), proposal))
    proposals_to_check = [seed] + [proposal for _, proposal in sorted(matches, key=lambda row: -row[0])[:8]]
    bin_w = max(2, round(8 * s))
    n_bins = 256 // bin_w + 1
    ext_err = max(1.5, config.mask_extension_error * s)
    ext_margin = max(0.75, config.mask_extension_margin * s)
    min_comp = max(6, round(seed.size * 0.002))
    for proposal in proposals_to_check:
        pixels = observed_f[~proposal]
        if len(pixels) < 10:
            continue
        bins = (pixels // bin_w).astype(int)
        keys = bins[:, 0] * (n_bins * n_bins) + bins[:, 1] * n_bins + bins[:, 2]
        _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
        common = np.argsort(counts)[-24:]
        palette = np.array(
            [pixels[inv == idx].mean(axis=0) for idx in common if counts[idx] >= max(2, len(pixels) * 0.003)],
            dtype=np.float32,
        ).reshape(-1, 3)
        neutral_material = (
            (np.ptp(observed_f, axis=2) < max(6.0, 20.0 * s))
            & (gray > np.percentile(gray[seed], 90) + max(2.5, 10.0 * s))
        )
        bright = observed_f[(~seed) & ((gray >= np.percentile(gray, 85)) | neutral_material)]
        if len(bright):
            b_bins = (bright // bin_w).astype(int)
            b_keys = b_bins[:, 0] * (n_bins * n_bins) + b_bins[:, 1] * n_bins + b_bins[:, 2]
            _, b_inv, b_counts = np.unique(b_keys, return_inverse=True, return_counts=True)
            extra = [bright[b_inv == idx].mean(axis=0) for idx in np.argsort(b_counts)[-12:] if b_counts[idx] >= 3]
            if extra:
                palette = np.vstack((palette, extra))
        if len(palette) < 2:
            continue
        transformed = fit['T'] * palette + fit['offset']
        inside_colors = observed_f[proposal]
        normal_error = np.min(np.max(np.abs(inside_colors[:, None] - palette), axis=2), axis=1)
        dark_error = np.min(np.max(np.abs(inside_colors[:, None] - transformed), axis=2), axis=1)
        neutral_continuation = (
            (np.ptp(inside_colors, axis=1) < max(4.0, 15.0 * s))
            & (inside_colors.mean(axis=1) > fit['offset'] + max(2.0, 8.0 * s))
            & (dark_error < max(1.5, 6.0 * s))
        )
        compatible = (
            (dark_error < ext_err)
            & ((dark_error + ext_margin < normal_error) | neutral_continuation)
        )
        refined = np.zeros(seed.shape, bool)
        refined[proposal] = compatible
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            refined.astype(np.uint8), connectivity=4,
        )
        keep = [
            lbl for lbl in np.unique(labels[seed])
            if lbl > 0 and stats[lbl, cv2.CC_STAT_AREA] >= min_comp
        ]
        refined = np.isin(labels, keep) if keep else np.zeros(seed.shape, bool)
        if refined.any():
            refined = _fill_enclosed_holes(refined, gray, s)
        if proposal is seed:
            # Exclude pixels already explained by unmodified exterior colors.
            best = (refined, fit)
            continue
        candidate_fit = _fit_dark_layer(observed_f, refined, config=config)
        if (candidate_fit and refined.sum() > best[0].sum() * 1.05
                and candidate_fit['confidence'] >= fit['confidence'] * 0.8):
            best = (refined, candidate_fit)
    return best


def remove_black_spots(observed, *, config=None, **overrides):
    """Reverse supported dark overlays in a BGR uint8 image, without resizing.

    Uses `BlackSpotConfig` settings (or keyword overrides) to check connected
    dark shapes and polygons, then fits their opacity. Opaque or ambiguous
    regions are left alone. The input is never modified.
    """
    cfg = _resolve_config(config, DEFAULT_BLACK_SPOT_CONFIG, overrides)
    height, width = observed.shape[:2]
    scale = min(1.0, 144 / max(height, width))
    sample = observed if scale == 1 else cv2.resize(
        observed, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    dark_scale = _dark_brightness_scale(sample) if cfg.scale_for_dark_images else 1.0
    candidates = _dark_region_candidates(sample, config=cfg)
    strength = np.zeros(sample.shape[:2], np.float32)
    T = np.ones(sample.shape[:2], np.float32)
    offset = np.zeros(sample.shape[:2], np.float32)
    layers = []
    # Separate pieces of one overlay share T and the neutral color offset.
    # Merge them before using exterior colors to refine their masks.
    for region, kind in candidates:
        fit = _fit_dark_layer(sample, region, config=cfg)
        if fit is None or 1 / fit['T'] > cfg.max_brightening_gain + 1e-6:
            continue
        strong_poly = (
            kind != 'connected dark shape'
            and fit['confidence'] >= cfg.min_interior_confidence * 0.65
        )
        layer = next((layer for layer in layers
                      if abs(layer['fit']['T'] - fit['T']) < 0.035
                      and abs(layer['fit']['offset'] - fit['offset']) < 3), None)
        if layer is None:
            layers.append(dict(region=region.copy(), fit=fit, kind=kind, has_polygon=strong_poly))
        else:
            layer['region'] |= region
            layer['has_polygon'] = layer['has_polygon'] or strong_poly
            if fit['confidence'] > layer['fit']['confidence']:
                layer['fit'], layer['kind'] = fit, kind
    for layer in layers:
        region, fit, kind = layer['region'], layer['fit'], layer['kind']
        combined_fit = _fit_dark_layer(sample, region, config=cfg)
        if combined_fit and combined_fit['confidence'] > fit['confidence']:
            fit = combined_fit
        region, fit = _extend_dark_region(sample, region, fit, candidates, config=cfg)
        if dark_scale < 0.6 and region.mean() < 0.025:
            continue
        touches_border = region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any()
        minimum_confidence = (
            cfg.min_border_confidence
            if (not layer['has_polygon']) and touches_border
            else cfg.min_interior_confidence
        )
        if fit['confidence'] < minimum_confidence or 1 / fit['T'] > cfg.max_brightening_gain + 1e-6:
            continue
        accepted = region & (fit['confidence'] > strength)
        strength[accepted] = fit['confidence']
        T[accepted] = fit['T']
        offset[accepted] = fit['offset']
    strength = cv2.resize(strength, (width, height), interpolation=cv2.INTER_NEAREST)
    # Strong evidence permits full reversal; weaker fits retain a partial blend.
    strength = np.minimum(strength / cfg.full_removal_confidence, 1.0)
    T = cv2.resize(T, (width, height), interpolation=cv2.INTER_NEAREST)
    offset = cv2.resize(offset, (width, height), interpolation=cv2.INTER_NEAREST)
    out = observed.copy()
    observed = observed.astype(np.float32)
    # Dark layers: observed = T * original + alpha * overlay_color.
    # The fitted offset equals alpha * overlay_color.
    restored = (observed - offset[..., None]) / T[..., None]
    # Leave pixels alone when the fitted model implies impossible source colors.
    possible = np.all(
        (restored >= cfg.restored_min_pixel) & (restored <= cfg.restored_max_pixel),
        axis=2,
    )
    mask = (strength > 0) & possible
    restored = np.clip(restored, 0, 255)
    out[mask] = np.clip(np.rint(observed[mask] * (1 - strength[mask, None])
                               + restored[mask] * strength[mask, None]), 0, 255).astype(np.uint8)
    return out


@lru_cache(maxsize=1)
def _drop_kernel_bank():
    """Precompute blurred additive LINE_4 streak/drop kernels for dy in (5, 4, 6), dx in -6..6."""
    bank = {}
    for dy in (5, 4, 6):
        for dx in range(-6, 7):
            pad = 2
            mask = np.zeros((dy + 2 * pad + 1, abs(dx) + 2 * pad + 1), np.float32)
            x0 = pad + max(0, -dx)
            cv2.line(mask, (x0, pad), (x0 + dx, pad + dy), 1.0, thickness=1, lineType=cv2.LINE_4)
            blurred = cv2.blur(mask, (3, 3), borderType=cv2.BORDER_CONSTANT)
            ys, xs = np.where(blurred > 1e-6)
            kernel = blurred[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            kh, kw = kernel.shape
            padded = np.zeros((kh + 2, kw + 2), np.float32)
            padded[1:-1, 1:-1] = kernel
            dy_k = padded[1:, :] - padded[:-1, :]
            dx_k = padded[:, 1:] - padded[:, :-1]
            m_y = np.abs(dy_k) > 0.05
            m_x = np.abs(dx_k) > 0.05
            dk = np.concatenate([dy_k[m_y], dx_k[m_x]])
            k_zm = kernel - kernel.mean()
            k_norm = k_zm / (float(np.linalg.norm(k_zm)) + 1e-6)
            ox = max(0, -dx)
            line_mask = np.zeros((dy + 1, abs(dx) + 1), np.uint8)
            cv2.line(line_mask, (ox, 0), (ox + dx, dy), 1, thickness=1, lineType=cv2.LINE_4)
            ly, lx = np.where(line_mask > 0)
            line_off = (ly.astype(np.int32), (lx - ox).astype(np.int32))
            area_w = float(np.sqrt((kernel > 0.05).sum()))
            bank[(dx, dy)] = (kernel, padded, m_y, m_x, dk, k_zm, k_norm, line_off, area_w)
    return bank


def _estimate_drop_residual(img_f):
    """Estimate neutral additive bright excess above local elliptical opening."""
    h, w = img_f.shape[:2]
    k = 9 if min(h, w) >= 32 else 7
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(img_f, cv2.MORPH_OPEN, kernel)
    diff = img_f - bg
    d_med = np.median(diff, axis=2)
    d_ptp = np.ptp(diff, axis=2)
    clipped = img_f.max(axis=2) >= 214.0
    return np.where((d_ptp <= 24.0) | clipped, np.maximum(d_med, 0.0), 0.0)


def _fit_white_drop(img_f, y, x, entry, amp_range, min_inlier, max_ratio):
    """Verify and fit an additive white drop template at (y, x) via 3-channel gradients."""
    kernel, padded, m_y, m_x, dk_full, _, _ = entry
    kh, kw = kernel.shape
    h, w = img_f.shape[:2]
    y0, x0 = y - 1, x - 1
    y1, x1 = y + kh + 1, x + kw + 1

    if y0 >= 0 and x0 >= 0 and y1 <= h and x1 <= w:
        patch = img_f[y0:y1, x0:x1]
        dy_im = patch[1:, :, :] - patch[:-1, :, :]
        dx_im = patch[:, 1:, :] - patch[:, :-1, :]
        dim = np.concatenate([dy_im[m_y], dx_im[m_x]], axis=0)
        p_y_hi = np.maximum(patch[1:, :, :], patch[:-1, :, :]).max(axis=2)
        p_x_hi = np.maximum(patch[:, 1:, :], patch[:, :-1, :]).max(axis=2)
        hi = np.concatenate([p_y_hi[m_y], p_x_hi[m_x]])
        dk = dk_full
        kp_c = padded
    else:
        cy0, cx0 = max(0, y0), max(0, x0)
        cy1, cx1 = min(h, y1), min(w, x1)
        if (cy1 - cy0) < 4 or (cx1 - cx0) < 3:
            return None
        patch = img_f[cy0:cy1, cx0:cx1]
        kp_c = padded[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        if kp_c.max() < 0.25:
            return None
        dy_k = kp_c[1:, :] - kp_c[:-1, :]
        dx_k = kp_c[:, 1:] - kp_c[:, :-1]
        my_c = np.abs(dy_k) > 0.05
        mx_c = np.abs(dx_k) > 0.05
        dk = np.concatenate([dy_k[my_c], dx_k[mx_c]])
        if len(dk) < 8:
            return None
        dy_im = patch[1:, :, :] - patch[:-1, :, :]
        dx_im = patch[:, 1:, :] - patch[:, :-1, :]
        dim = np.concatenate([dy_im[my_c], dx_im[mx_c]], axis=0)
        p_y_hi = np.maximum(patch[1:, :, :], patch[:-1, :, :]).max(axis=2)
        p_x_hi = np.maximum(patch[:, 1:, :], patch[:, :-1, :]).max(axis=2)
        hi = np.concatenate([p_y_hi[my_c], p_x_hi[mx_c]])

    unclipped = hi < 214.0
    n_unc = int(unclipped.sum())
    if n_unc < 8:
        unclipped = hi < 250.0
        n_unc = int(unclipped.sum())
        if n_unc < 8:
            return None

    dk_u = dk[unclipped]
    dim_u = dim[unclipped]
    amplitude = float(np.median(dim_u / dk_u[:, None]))
    if not (amp_range[0] <= amplitude <= amp_range[1]):
        return None

    err_before = float(np.abs(dim_u).mean())
    if err_before < 8.0:
        return None
    resid = np.abs(dim_u - amplitude * dk_u[:, None])
    err_after = float(resid.mean())
    if err_after > err_before * max_ratio:
        return None
    inlier_frac = float((resid.max(axis=1) <= max(6.5, amplitude * 0.05)).mean())
    if inlier_frac < min_inlier:
        return None

    active = kp_c > 0.05
    rest = patch[active] - amplitude * kp_c[active, None]
    if float(rest.min()) < -10.0 or float((rest < -4.0).mean()) > 0.04:
        return None

    energy_explained = (err_before - err_after) * n_unc
    score = inlier_frac * (1.0 - err_after / err_before)
    return dict(y=y, x=x, A=amplitude, score=score, energy=energy_explained, inlier=inlier_frac)


def _blur3_roi(mask, ry0, ry1, rx0, rx1):
    """Compute bit-exact 3x3 box blur with BORDER_REFLECT_101 on `mask[ry0:ry1, rx0:rx1]`."""
    h, w = mask.shape
    iy0, iy1 = max(0, ry0 - 1), min(h, ry1 + 1)
    ix0, ix1 = max(0, rx0 - 1), min(w, rx1 + 1)
    sub = mask[iy0:iy1, ix0:ix1]
    top = 1 if ry0 == 0 else 0
    bot = 1 if ry1 == h else 0
    left = 1 if rx0 == 0 else 0
    right = 1 if rx1 == w else 0
    if top or bot or left or right:
        sub = cv2.copyMakeBorder(sub, top, bot, left, right, cv2.BORDER_REFLECT_101)
    return cv2.blur(sub, (3, 3))[1:-1, 1:-1]


def _fit_incremental_drop(
    cur_f,
    mask,
    cur_blur,
    x0,
    y0,
    line_off,
    amp_bounds,
    amp_fixed,
    min_inlier,
    max_ratio,
    *,
    min_pairs=6,
    min_underflow=-10.0,
    allow_fixed_fallback=False,
    res_p=None,
    min_res_ratio=0.0,
):
    """Verify and score adding one logical-OR LINE_4 drop at `(x0, y0)` against `cur_f`."""
    h, w = cur_f.shape[:2]
    ly, lx = line_off
    py = y0 + ly
    px = x0 + lx
    inb = (py >= 0) & (py < h) & (px >= 0) & (px < w)
    if not np.any(inb):
        return None
    py, px = py[inb], px[inb]
    new_mask = mask[py, px] == 0.0
    if not np.any(new_mask):
        return None
    ry0 = max(0, int(py.min()) - 2)
    ry1 = min(h, int(py.max()) + 3)
    rx0 = max(0, int(px.min()) - 2)
    rx1 = min(w, int(px.max()) + 3)
    if ry1 - ry0 < 2 or rx1 - rx0 < 2:
        return None
    py_new, px_new = py[new_mask], px[new_mask]
    mask[py_new, px_new] = 1.0
    b_new = _blur3_roi(mask, ry0, ry1, rx0, rx1)
    mask[py_new, px_new] = 0.0
    dk_map = b_new - cur_blur[ry0:ry1, rx0:rx1]
    if dk_map.max() < 0.15:
        return None

    patch = cur_f[ry0:ry1, rx0:rx1]
    dy_k = dk_map[1:, :] - dk_map[:-1, :]
    dx_k = dk_map[:, 1:] - dk_map[:, :-1]
    my = np.abs(dy_k) > 0.05
    mx = np.abs(dx_k) > 0.05
    dk = np.concatenate([dy_k[my], dx_k[mx]])
    if len(dk) < min_pairs:
        return None

    dy_im = patch[1:, :, :] - patch[:-1, :, :]
    dx_im = patch[:, 1:, :] - patch[:, :-1, :]
    dim = np.concatenate([dy_im[my], dx_im[mx]], axis=0)
    hi = np.concatenate([
        np.maximum(patch[1:, :, :], patch[:-1, :, :]).max(axis=2)[my],
        np.maximum(patch[:, 1:, :], patch[:, :-1, :]).max(axis=2)[mx],
    ])
    unc = hi < 214.0
    n_unc = int(unc.sum())
    if n_unc < min_pairs:
        unc = hi < 250.0
        n_unc = int(unc.sum())
        if n_unc < min_pairs:
            return None

    dk_u = dk[unc]
    dim_u = dim[unc]
    a_est = float(np.median(dim_u / dk_u[:, None]))
    if amp_bounds[0] <= a_est <= amp_bounds[1]:
        a_use = a_est
    elif allow_fixed_fallback and amp_fixed is not None:
        a_use = amp_fixed
    else:
        return None

    err_b = float(np.abs(dim_u).mean())
    if err_b < 8.0:
        return None
    resid = np.abs(dim_u - a_use * dk_u[:, None])
    err_a = float(resid.mean())
    ratio = err_a / err_b
    if ratio > max_ratio:
        return None
    inl = float((resid.max(axis=1) <= max(6.5, a_use * 0.055)).mean())
    if inl < min_inlier:
        return None

    active = dk_map > 0.05
    rest = patch[active] - a_use * dk_map[active, None]
    if float(rest.min()) < min_underflow or float((rest < -4.0).mean()) > 0.04:
        return None

    if min_res_ratio > 0.0 and res_p is not None:
        core = dk_map >= 0.22
        if np.any(core):
            exp_mean = float((a_use * dk_map[core]).mean())
            obs_mean = float(res_p[ry0:ry1, rx0:rx1][core].mean())
            if obs_mean < min_res_ratio * exp_mean:
                return None

    return dict(
        x0=x0, y0=y0, A=a_use, score=inl * (1.0 - ratio), energy=(err_b - err_a) * n_unc,
        inl=inl, py_new=py_new, px_new=px_new, dk_map=dk_map, roi=(ry0, ry1, rx0, rx1),
    )


def _scan_drop_templates(img_f, res_pad, res_dil, pad_s1, bank, keys, ncc_thr, max_k, cfg):
    """Score candidate streak kernels via normalized cross-correlation and gradient verification."""
    k_cands = []
    for key in keys:
        entry = bank[key]
        kernel, area_w = entry[0], entry[8]
        kh, kw = kernel.shape
        if kh > res_pad.shape[0] or kw > res_pad.shape[1]:
            continue
        ncc = cv2.matchTemplate(res_pad, kernel, cv2.TM_CCOEFF_NORMED)
        center_res = res_dil[kh // 2:kh // 2 + ncc.shape[0], kw // 2:kw // 2 + ncc.shape[1]]
        valid = (ncc >= ncc_thr) & (center_res >= 34.0)
        if not np.any(valid):
            continue
        ndil = cv2.dilate(ncc, np.ones((5, 5), np.uint8))
        py, px = np.where(valid & (ncc == ndil))
        if len(py) < cfg.min_drops:
            continue
        vals = ncc[py, px]
        top_n = min(12, len(vals))
        top_idx = np.argpartition(-vals, top_n - 1)[:top_n]
        k_cands.append((
            float(vals[top_idx].sum()) * area_w,
            key,
            py[top_idx] - pad_s1,
            px[top_idx] - pad_s1,
            vals[top_idx],
        ))
    k_cands.sort(key=lambda item: -item[0])

    amp_bounds = (cfg.min_amplitude, cfg.max_amplitude)
    best_template = None
    for _, key, cand_y, cand_x, cand_v in k_cands[:max_k]:
        entry7 = bank[key][:7]
        order = np.argsort(-cand_v)
        hits = []
        used = []
        n_rem = len(order)
        for ii in order:
            if len(hits) + n_rem < cfg.min_drops:
                break
            n_rem -= 1
            y0_c, x0_c = int(cand_y[ii]), int(cand_x[ii])
            best_loc = None
            for oy in (0, -1, 1):
                for ox in (0, -1, 1):
                    fit = _fit_white_drop(
                        img_f, y0_c + oy, x0_c + ox, entry7,
                        amp_bounds, cfg.detect_min_inlier, cfg.detect_max_error_ratio,
                    )
                    if fit and (best_loc is None or fit["energy"] > best_loc["energy"]):
                        best_loc = fit
                if best_loc and best_loc["inlier"] >= 0.90:
                    break
            if best_loc and all(abs(best_loc["y"] - u["y"]) + abs(best_loc["x"] - u["x"]) > 3 for u in used):
                hits.append(best_loc)
                used.append(best_loc)
        if len(hits) >= cfg.min_drops:
            amplitudes = np.array([f["A"] for f in hits])
            amp_med = float(np.median(amplitudes))
            cons = [f for f in hits if abs(f["A"] - amp_med) <= cfg.amplitude_tolerance]
            if len(cons) >= cfg.min_drops:
                tot_e = sum(f["energy"] for f in cons)
                tot_s = sum(f["score"] for f in cons)
                mean_inl = float(np.mean([f["inlier"] for f in cons]))
                cand = (tot_e * (0.5 + 0.5 * mean_inl), len(cons), tot_s, key, amp_med)
                if best_template is None or cand[0] > best_template[0]:
                    best_template = cand
    return best_template


def remove_white_drops(observed, *, config=None, **overrides):
    """Subtract synthetic additive 3x3-blurred bulk white rain/salt drops at native resolution.

    Uses `WhiteDropConfig` settings (or keyword overrides) to lock onto the shared
    streak template across multiple verified drops, then reconstructs the exact
    logical-OR blurred rain mask with `BORDER_REFLECT_101` before subtracting.
    The input is never modified.
    """
    cfg = _resolve_config(config, DEFAULT_WHITE_DROP_CONFIG, overrides)
    h, w = observed.shape[:2]
    if min(h, w) < 16:
        return observed.copy()
    img_f = observed.astype(np.float32)
    res = _estimate_drop_residual(img_f)
    if int((res > 18.0).sum()) < 10 or float(res.max()) < 28.0:
        return observed.copy()

    bank = _drop_kernel_bank()
    pad_s1 = 4
    res_pad = cv2.copyMakeBorder(res, pad_s1, pad_s1, pad_s1, pad_s1, cv2.BORDER_CONSTANT, value=0.0)
    res_dil = cv2.dilate(res_pad, np.ones((5, 5), np.uint8))

    keys_dy5 = [(dx, 5) for dx in range(-6, 7)]
    best_template = _scan_drop_templates(img_f, res_pad, res_dil, pad_s1, bank, keys_dy5, 0.58, 8, cfg)
    if best_template is None:
        keys_alt = [(dx, dy) for dy in (4, 6) for dx in range(-6, 7)]
        best_template = _scan_drop_templates(img_f, res_pad, res_dil, pad_s1, bank, keys_alt, 0.65, 5, cfg)

    if best_template is None:
        return observed.copy()

    _, n_hits, tot_score, best_key, amp_med = best_template
    if n_hits < cfg.min_drops or (n_hits == 2 and tot_score < cfg.min_pair_score):
        return observed.copy()

    dx, dy = best_key
    entry = bank[best_key]
    kernel, k_zm, line_off = entry[0], entry[5], entry[7]
    kh, kw = kernel.shape
    pad_y, pad_x = kh, kw
    x_shift = 1 + max(0, -dx)
    y_shift = 1

    mask = np.zeros((h, w), np.float32)
    cur_blur = np.zeros((h, w), np.float32)
    cur_f = img_f.copy()
    peel_bounds = (amp_med - cfg.peel_amplitude_tolerance, amp_med + cfg.peel_amplitude_tolerance)
    tight_bounds = (amp_med - cfg.amplitude_tolerance, amp_med + cfg.amplitude_tolerance)

    def _apply_drop(fit):
        ry0, ry1, rx0, rx1 = fit["roi"]
        cur_f[ry0:ry1, rx0:rx1] = np.clip(
            cur_f[ry0:ry1, rx0:rx1] - fit["A"] * fit["dk_map"][:, :, None], 0.0, 255.0
        )
        mask[fit["py_new"], fit["px_new"]] = 1.0
        cur_blur[ry0:ry1, rx0:rx1] = _blur3_roi(mask, ry0, ry1, rx0, rx1)

    for _round in range(3):
        for _pass in range(cfg.max_passes + 2):
            res_p = _estimate_drop_residual(cur_f)
            if int((res_p > 15.0).sum()) < 6 or float(res_p.max()) < 22.0:
                break
            res_b = cv2.copyMakeBorder(res_p, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
            corr = cv2.matchTemplate(res_b, k_zm, cv2.TM_CCORR)
            cdil = cv2.dilate(corr, np.ones((5, 5), np.uint8))
            cand_y, cand_x = np.where((corr == cdil) & (corr > 12.0))
            if len(cand_y) == 0:
                break
            order = np.argsort(-corr[cand_y, cand_x])
            applied = 0
            for idx in order:
                fy = int(cand_y[idx]) - pad_y
                fx = int(cand_x[idx]) - pad_x
                ry0_c, ry1_c = max(0, fy), min(h, fy + kh)
                rx0_c, rx1_c = max(0, fx), min(w, fx + kw)
                if ry1_c <= ry0_c or rx1_c <= rx0_c or float(res_p[ry0_c:ry1_c, rx0_c:rx1_c].max()) < 22.0:
                    continue
                x0_base = fx + x_shift
                y0_base = fy + y_shift
                best_f = None
                for oy in (0, -1, 1):
                    for ox in (0, -1, 1):
                        fit = _fit_incremental_drop(
                            cur_f, mask, cur_blur, x0_base + ox, y0_base + oy, line_off,
                            peel_bounds, amp_med, cfg.peel_min_inlier, cfg.peel_max_error_ratio,
                            min_pairs=6, allow_fixed_fallback=False,
                        )
                        if fit and (best_f is None or fit["score"] > best_f["score"]):
                            best_f = fit
                    if best_f and best_f["inl"] >= 0.92:
                        break
                if best_f is not None:
                    _apply_drop(best_f)
                    applied += 1
            if applied == 0:
                break

        res_p = _estimate_drop_residual(cur_f)
        if float(res_p.max()) < 24.0:
            break
        res_b = cv2.copyMakeBorder(res_p, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
        corr = cv2.matchTemplate(res_b, k_zm, cv2.TM_CCORR)
        cdil = cv2.dilate(corr, np.ones((5, 5), np.uint8))
        cand_y, cand_x = np.where((corr == cdil) & (corr > 6.0))
        unlocked = 0
        if len(cand_y) > 0:
            order = np.argsort(-corr[cand_y, cand_x])
            for idx in order:
                fy = int(cand_y[idx]) - pad_y
                fx = int(cand_x[idx]) - pad_x
                ry0_c, ry1_c = max(0, fy), min(h, fy + kh)
                rx0_c, rx1_c = max(0, fx), min(w, fx + kw)
                if ry1_c <= ry0_c or rx1_c <= rx0_c:
                    continue
                roi_pk = float(res_p[ry0_c:ry1_c, rx0_c:rx1_c].max())
                if roi_pk < 24.0:
                    continue
                x0_base = fx + x_shift
                y0_base = fy + y_shift
                is_border = fy <= 2 or fy + kh >= h - 2 or fx <= 2 or fx + kw >= w - 2
                best_f = None
                if roi_pk >= 75.0:
                    for oy in (0, -1, 1):
                        for ox in (0, -1, 1):
                            fit = _fit_incremental_drop(
                                cur_f, mask, cur_blur, x0_base + ox, y0_base + oy, line_off,
                                tight_bounds, amp_med, 0.38, 0.38,
                                min_pairs=8, min_underflow=-5.0, allow_fixed_fallback=(roi_pk >= 115.0),
                                res_p=res_p, min_res_ratio=0.55,
                            )
                            if fit and (best_f is None or fit["energy"] > best_f["energy"]):
                                best_f = fit
                if best_f is None and is_border:
                    for oy in (0, -1, 1, -2, 2):
                        for ox in (0, -1, 1, -2, 2):
                            fit = _fit_incremental_drop(
                                cur_f, mask, cur_blur, x0_base + ox, y0_base + oy, line_off,
                                peel_bounds, amp_med, 0.68, 0.36,
                                min_pairs=4, min_underflow=-8.0, allow_fixed_fallback=True,
                            )
                            if fit and (best_f is None or fit["energy"] > best_f["energy"]):
                                best_f = fit
                if best_f is not None:
                    _apply_drop(best_f)
                    unlocked += 1
        if unlocked == 0:
            break

    return np.rint(cur_f).astype(np.uint8)


def remove_overlays(observed, *, white_config=None, black_config=None, drop_config=None):
    """Remove white circles, black spots, and bulk white drops at original resolution."""
    cleaned = remove_black_spots(
        remove_white_circles(observed, config=white_config),
        config=black_config,
    )
    return remove_white_drops(cleaned, config=drop_config)


def enhance_dark_sign(
    img_bgr,
    *,
    gamma=0.80,
    clip_limit=1.5,
    max_gain=4.5,
    dark_threshold=50.0,
    tile_grid_size=(4, 4),
):
    """Conditionally enhance severely underexposed BGR uint8 signs in LAB-L.

    Leaves crops with mean LAB lightness >= `dark_threshold` untouched.
    Applies a black-anchored bounded contrast stretch (`max_gain`) followed by
    gentle midtone gamma (< 1 lifts shadows) and optional mild CLAHE
    (`clip_limit=0` skips CLAHE). The input is never modified.
    """
    if gamma <= 0:
        raise ValueError("gamma must be > 0.")
    if clip_limit < 0:
        raise ValueError("clip_limit must be >= 0.")
    if max_gain <= 0:
        raise ValueError("max_gain must be > 0.")
    if dark_threshold < 0:
        raise ValueError("dark_threshold must be >= 0.")

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0]
    if float(lightness.mean()) >= dark_threshold:
        return img_bgr.copy()

    lf = lightness.astype(np.float32)
    lo = float(np.percentile(lf, 2))
    hi = float(np.percentile(lf, 98))
    target_low = min(lo, 8.0)
    gain = min((180.0 - target_low) / max(hi - lo, 12.0), max_gain)
    stretched = np.clip(target_low + (lf - lo) * gain, 0.0, 255.0)
    if gamma != 1.0:
        span = max(255.0 - target_low, 1.0)
        norm = np.clip((stretched - target_low) / span, 0.0, 1.0)
        stretched = target_low + span * (norm ** gamma)
    lightness = np.clip(np.rint(stretched), 0, 255).astype(np.uint8)
    if clip_limit > 0:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        lightness = clahe.apply(lightness)
    lab[:, :, 0] = lightness
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess(img_bgr, *, size=IMG_SIZE, method="none"):
    """Resize the full crop and optionally apply one treatment.

    method: 'none', 'clahe' (LAB L), 'white_balance' (bounded gray-world),
    'median' (3x3), 'exposure_gamma', 'local_gain', 'bilateral', 'salt_pepper',
    'median_native', 'white_circles', 'black_spots', or 'overlay_cleanup'.
    Salt/pepper repair, native median, and overlay removal run BEFORE resize;
    other treatments follow resize. See the notebook for measured results.
    Input pixels are never modified. Invalid inputs raise
    ValueError; image decoding and unreadable-file handling belong to the caller.
    """
    # simple validations 
    if (not isinstance(img_bgr, np.ndarray) or img_bgr.dtype != np.uint8
            or img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.size == 0):
        raise ValueError("Expected a nonempty HxWx3 BGR uint8 image.")
    
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("size must be a positive integer.")
    
    if method not in ("none", "clahe", "white_balance", "median",
                      "exposure_gamma", "local_gain", "bilateral", "salt_pepper",
                      "median_native", "white_circles", "black_spots", "overlay_cleanup"):
        raise ValueError(f"Unknown preprocessing method: {method!r}")

    if method == "salt_pepper":
        img_bgr = _repair_salt_pepper(img_bgr)
    elif method == "median_native":
        img_bgr = cv2.medianBlur(img_bgr, 3)
    elif method == "white_circles":
        img_bgr = remove_white_circles(img_bgr)
    elif method == "black_spots":
        img_bgr = remove_black_spots(img_bgr)
    elif method == "overlay_cleanup":
        img_bgr = remove_overlays(img_bgr)

    height, width = img_bgr.shape[:2]
    if (height, width) == (size, size):
        out = img_bgr.copy()
    else:
        # law kbeer sa8ro (INTER_AREA) law so8nn 23mlo stretch (INTER_LINEAR) 3shan a7faz 3la details
        is_shrinking = height >= size and width >= size

        if is_shrinking:
            interpolation_method = cv2.INTER_AREA
        else:
            interpolation_method = cv2.INTER_LINEAR

        # Resize the image
        out = cv2.resize(img_bgr, (size, size), interpolation=interpolation_method)

    if method == "clahe":
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _clahe().apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    elif method == "white_balance":
        # here I am getting the mean of all channels then apply a gain to match small channel mean to the rest
        means = out.mean(axis=(0, 1))

        safe_means = np.maximum(means, 1.0)
        ideal_gains = means.mean() / safe_means
        # apply a threshold to not be less than 80 or more than 120 percent of the original value to avoid overexposure or underexposure
        gains = np.clip(ideal_gains, 0.8, 1.2)

        out = np.clip(out.astype(np.float32) * gains, 0, 255).astype(np.uint8)

    elif method == "median":
        out = cv2.medianBlur(out, 3)

    elif method == "bilateral":
        out = cv2.bilateralFilter(out, d=5, sigmaColor=25, sigmaSpace=2)

    elif method in ("exposure_gamma", "local_gain"):
        ycc = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        light = ycc[:, :, 0]
        if method == "exposure_gamma":
            # Calculate the average brightness of the image
            level = float(light.mean())
            gamma = 0.75 if level < 60 else 1.25 if level > 180 else 1.0
            if gamma == 1.0:
                return out
            ycc[:, :, 0] = cv2.LUT(light, _gamma_lut(gamma))

        else:
            # A deliberately mild illumination-field experiment, not inpainting
            # or a full Retinex implementation. Zero-valued pixels stay zero.
            # Configurable compensation thresholds
            MIN_GAIN = 0.75
            MAX_GAIN = 1.50
            EPSILON_OFFSET = 10.0  # Prevents division by zero and dampens contrast swings

            #Convert luminance to float for math operations
            luma = light.astype(np.float32)

            # Estimate broad illumination field using scale-dependent blur
            blur_sigma = max(size / 8.0, 1.0)
            illumination = cv2.GaussianBlur(luma, ksize=(0, 0), sigmaX=blur_sigma)

            # Calculate dynamic gain to bring local light closer to global average
            target_brightness = illumination.mean() + EPSILON_OFFSET
            local_brightness = illumination + EPSILON_OFFSET
            gain = np.clip(target_brightness / local_brightness, MIN_GAIN, MAX_GAIN)

            # Apply correction, round, clamp to valid 8-bit bounds, and update Y-channel
            corrected_luma = np.clip(np.rint(luma * gain), 0, 255).astype(np.uint8)
            ycc[:, :, 0] = corrected_luma
        out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return out
