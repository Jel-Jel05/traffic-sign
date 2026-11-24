"""THE JSON:

Input/output are BGR uint8. The default only resizes to the shared IMG_SIZE.
See preprocessing.ipynb for measured choices methods are alternatives, not a stack.
"""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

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


@lru_cache(maxsize=1)
def _clahe():
    # Reuse the histogram processor instead of constructing it for every image. that is a new linrary I found
    # here I used tilegride to adjust the contast locally instead of the whole image as in the evidence analysis  we found 
    # blob of light or dark spots which might make the preprocess worse if not tiled 
    return cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))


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


_ANGLES_480 = np.linspace(0, 2 * np.pi, 480, endpoint=False)
_COS_480 = np.cos(_ANGLES_480)
_SIN_480 = np.sin(_ANGLES_480)


def _fast_median_1d(arr):
    """Return exact median of a finite numeric array without NaN-check overhead."""
    flat = np.sort(arr.ravel())
    mid = len(flat) >> 1
    return float(flat[mid] if (len(flat) & 1) else 0.5 * (flat[mid - 1] + flat[mid]))


def _median_ptp_axis(arr3, axis=1):
    """Return exact 3-channel (median, peak-to-peak) along the given channel axis."""
    sorted_vals = np.sort(arr3, axis=axis)
    return sorted_vals.take(1, axis=axis), sorted_vals.take(2, axis=axis) - sorted_vals.take(0, axis=axis)


def _circle_summary(points, cx, cy, sorted_err, tolerance):
    """Validate final residual median error and compute angular coverage in degrees."""
    n = len(points)
    mid = n >> 1
    med_err = float(sorted_err[mid] if (n & 1) else 0.5 * (sorted_err[mid - 1] + sorted_err[mid]))
    if med_err > tolerance:
        return None
    angles = np.sort(np.arctan2(points[:, 1] - cy, points[:, 0] - cx))
    gaps = np.diff(angles)
    wrap_gap = float(angles[0] + 2.0 * np.pi - angles[-1])
    max_gap = float(gaps.max()) if len(gaps) else wrap_gap
    return cx, cy, None, med_err, float(np.degrees(2.0 * np.pi - max(max_gap, wrap_gap)))


def _fit_circle(points, tolerance=0.7):
    """Fit a circle to a partial contour via 5-step centered Kasa IRLS."""
    pts = points.astype(np.float64)
    if len(pts) < 10:
        return None
    for _ in range(5):
        x, y = pts[:, 0], pts[:, 1]
        mx, my = float(x.mean()), float(y.mean())
        u, v = x - mx, y - my
        suu, suv, svv = float(np.dot(u, u)), float(np.dot(u, v)), float(np.dot(v, v))
        det = suu * svv - suv * suv
        if det <= 1e-22 * (suu + svv) ** 2:
            return None
        rhs = u * u + v * v
        rhs_mean = float(rhs.mean())
        rc = rhs - rhs_mean
        bu, bv = 0.5 * float(np.dot(u, rc)), 0.5 * float(np.dot(v, rc))
        uc, vc = (svv * bu - suv * bv) / det, (suu * bv - suv * bu) / det
        r2 = uc * uc + vc * vc + rhs_mean
        if r2 <= 0.0:
            return None
        cx, cy, radius = mx + uc, my + vc, float(np.sqrt(r2))
        error = np.abs(np.hypot(x - cx, y - cy) - radius)
        s_err = np.sort(error)
        pos = 0.8 * (len(s_err) - 1)
        i0 = int(pos)
        q80 = s_err[i0] + (pos - i0) * (s_err[i0 + 1] - s_err[i0]) if i0 + 1 < len(s_err) else s_err[i0]
        keep = error <= (tolerance if tolerance >= q80 else q80)
        k_sum = int(keep.sum())
        if k_sum == len(pts) or k_sum < 10:
            break
        pts = pts[keep]
    else:
        s_err = np.sort(np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - radius))
    summary = _circle_summary(pts, cx, cy, s_err, tolerance)
    return (summary[0], summary[1], radius, summary[3], summary[4]) if summary else None


def _kasa_step_batch(x, y, mask):
    """Run one vectorized centered Kasa circle fit step for M active contours."""
    cnt = mask.sum(axis=1)
    mx = (x * mask).sum(axis=1) / cnt
    my = (y * mask).sum(axis=1) / cnt
    u = np.where(mask, x - mx[:, None], 0.0)
    v = np.where(mask, y - my[:, None], 0.0)
    suu, suv, svv = (u * u).sum(axis=1), (u * v).sum(axis=1), (v * v).sum(axis=1)
    det = suu * svv - suv * suv
    ok = det > 1e-22 * (suu + svv) ** 2
    rhs = np.where(mask, u * u + v * v, 0.0)
    rhs_mean = rhs.sum(axis=1) / cnt
    rc = np.where(mask, rhs - rhs_mean[:, None], 0.0)
    bu, bv = 0.5 * (u * rc).sum(axis=1), 0.5 * (v * rc).sum(axis=1)
    safe_det = np.where(ok, det, 1.0)
    uc, vc = (svv * bu - suv * bv) / safe_det, (suu * bv - suv * bu) / safe_det
    r2 = uc * uc + vc * vc + rhs_mean
    ok &= r2 > 0.0
    return ok, cnt, mx + uc, my + vc, np.sqrt(np.maximum(r2, 0.0))


def _fit_circles_batch(arc_list, tolerance=0.7):
    """Batch-fit circles across lists of 2D contour arrays grouped by length."""
    results = [None] * len(arc_list)
    by_len = {}
    for idx, arc in enumerate(arc_list):
        if len(arc) >= 10:
            by_len.setdefault(len(arc), []).append(idx)
    for length, idxs in by_len.items():
        if len(idxs) < 4:
            for i in idxs:
                results[i] = _fit_circle(arc_list[i], tolerance=tolerance)
            continue
        pts = np.stack([arc_list[i] for i in idxs], axis=0).astype(np.float64)
        n_batch = len(idxs)
        mask = np.ones((n_batch, length), dtype=bool)
        active = np.ones(n_batch, dtype=bool)
        cx = np.zeros(n_batch, dtype=np.float64)
        cy = np.zeros(n_batch, dtype=np.float64)
        rad = np.zeros(n_batch, dtype=np.float64)
        last_err = np.zeros((n_batch, length), dtype=np.float64)
        recompute_end = np.zeros(n_batch, dtype=bool)
        for it in range(5):
            if not np.any(active):
                break
            ai = np.flatnonzero(active)
            m_a = mask[ai]
            x, y = pts[ai, :, 0], pts[ai, :, 1]
            ok, cnt, cx_k, cy_k, rad_k = _kasa_step_batch(x, y, m_a)
            active[ai[~ok]] = False
            mask[ai[~ok]] = False
            if not np.any(ok):
                break
            ai_ok = ai[ok]
            cx[ai_ok], cy[ai_ok], rad[ai_ok] = cx_k[ok], cy_k[ok], rad_k[ok]
            err = np.abs(np.hypot(x[ok] - cx_k[ok, None], y[ok] - cy_k[ok, None]) - rad_k[ok, None])
            m_ok = m_a[ok]
            s_err = np.sort(np.where(m_ok, err, np.inf), axis=1)
            pos = 0.8 * (cnt[ok] - 1)
            i0 = pos.astype(np.intp)
            rows = np.arange(len(ai_ok))
            v0 = s_err[rows, i0]
            q80 = v0 + (pos - i0) * (s_err[rows, np.minimum(i0 + 1, length - 1)] - v0)
            keep = m_ok & (err <= np.maximum(tolerance, q80)[:, None])
            k_sum = keep.sum(axis=1)
            stop = (k_sum == cnt[ok]) | (k_sum < 10)
            if np.any(stop):
                active[ai_ok[stop]] = False
                last_err[ai_ok[stop]] = s_err[stop]
            if np.any(~stop):
                c_idx = ai_ok[~stop]
                mask[c_idx] = keep[~stop]
                if it == 4:
                    recompute_end[c_idx] = True
        for j in np.flatnonzero(mask.sum(axis=1) >= 10):
            p_j = pts[j, mask[j]]
            e_j = np.sort(np.abs(np.hypot(p_j[:, 0] - cx[j], p_j[:, 1] - cy[j]) - rad[j])) if recompute_end[j] else last_err[j, :len(p_j)]
            summary = _circle_summary(p_j, float(cx[j]), float(cy[j]), e_j, tolerance)
            if summary:
                results[idxs[j]] = (summary[0], summary[1], float(rad[j]), summary[3], summary[4])
    return results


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
    r_in, r_out = max(0.5, radius - 1.05), radius + 1.05
    ix = np.rint(cx + r_in * _COS_480).astype(np.int32)
    iy = np.rint(cy + r_in * _SIN_480).astype(np.int32)
    ox = np.rint(cx + r_out * _COS_480).astype(np.int32)
    oy = np.rint(cy + r_out * _SIN_480).astype(np.int32)
    valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height) & (ox >= 0) & (ox < width) & (oy >= 0) & (oy < height)
    if int(valid.sum()) < 16:
        return None
    ix, iy, ox, oy = ix[valid], iy[valid], ox[valid], oy[valid]
    keys = ((ix.astype(np.int64) * height + iy) * width + ox) * height + oy
    if len(keys) > 1:
        adj = np.empty(len(keys), dtype=bool)
        adj[0], adj[1:] = True, keys[1:] != keys[:-1]
        keys, ix, iy, ox, oy = keys[adj], ix[adj], iy[adj], ox[adj], oy[adj]
    if len(keys) > 1:
        order = np.argsort(keys)
        sk = keys[order]
        uniq = np.empty(len(sk), dtype=bool)
        uniq[0], uniq[1:] = True, sk[1:] != sk[:-1]
        idx = order[uniq]
        ix, iy, ox, oy = ix[idx], iy[idx], ox[idx], oy[idx]
    obs_f = observed if observed.dtype == np.float64 else observed.astype(np.float64)
    inner, outer = obs_f[iy, ix], obs_f[oy, ox]
    denom = 255.0 - outer
    usable = denom.min(axis=1) > 8.0
    if int(usable.sum()) < 12:
        return None
    inner, outer, denom = inner[usable], outer[usable], denom[usable]
    ix, iy, ox, oy = ix[usable], iy[usable], ox[usable], oy[usable]
    diff = inner - outer
    alpha, spread = _median_ptp_axis(diff / denom, axis=1)
    consistent = (
        (alpha >= 15.0 / 255.0) & (alpha < config.max_white_opacity)
        & (spread < config.max_channel_spread) & (diff.min(axis=1) >= 1.0)
    )
    if int(consistent.sum()) < 8:
        return None
    bin_top = max(0.901, config.max_white_opacity + 0.051)
    histogram, bins = np.histogram(alpha[consistent], bins=np.arange(0, bin_top, 0.025))
    index = int(np.argmax(histogram))
    mode = 0.5 * (bins[index] + bins[index + 1])
    cluster = consistent & (np.abs(alpha - mode) < 0.04)
    support = int(cluster.sum())
    fraction = support / len(alpha)
    if support < 10 or fraction < config.min_boundary_fraction:
        return None
    midpoints = np.column_stack(((ix[cluster] + ox[cluster]) * 0.5, (iy[cluster] + oy[cluster]) * 0.5))
    return _fast_median_1d(alpha[cluster]), fraction, support, midpoints


def _collect_unique_arcs(level, width, height):
    """Extract unique interior contours and overlapping sub-arcs across thresholds."""
    thresholds = np.unique(np.r_[
        _circle_thresholds(level),
        np.percentile(level, np.arange(5, 100, 5)).astype(int),
        np.arange(40, 246, 12),
    ]).astype(int)
    seen_arcs = set()
    unique_arcs = []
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
                key = arc.tobytes()
                if key not in seen_arcs:
                    seen_arcs.add(key)
                    unique_arcs.append(arc)
    return unique_arcs


def _cluster_circle_candidates(candidates, side):
    """Group fitted circle candidates that share an approximate center."""
    groups = []
    for row in sorted(candidates, key=lambda item: item['score'], reverse=True):
        group = next((g for g in groups if np.hypot(
            row['cx'] - float(np.median([item['cx'] for item in g])),
            row['cy'] - float(np.median([item['cy'] for item in g])),
        ) < max(1.5, side * 0.055)), None)
        if group is None:
            groups.append([row])
        elif all(abs(row['radius'] - item['radius']) > max(1.5, side * 0.035) for item in group):
            group.append(row)
    return groups


def _refine_group_centers(obs_f, groups, config):
    """Snap grouped candidate centers/radii to integer pixel coordinates."""
    accepted = []
    min_group_size = 2 if config.require_concentric_pair else 1
    for group in groups:
        if len(group) < min_group_size or max(row['fraction'] for row in group) <= config.min_group_peak_fraction:
            continue
        cx = float(np.median([row['cx'] for row in group]))
        cy = float(np.median([row['cy'] for row in group]))
        for row in group:
            best, best_score = row.copy(), -1
            for x in range(round(cx) - 1, round(cx) + 2):
                for y in range(round(cy) - 1, round(cy) + 2):
                    for radius in range(max(3, round(row['radius']) - 1), round(row['radius']) + 2):
                        blend = _white_boundary_blend(obs_f, x, y, max(0.5, radius - 0.35), config=config)
                        if blend and blend[2] * (0.5 + blend[1]) > best_score:
                            best_score = blend[2] * (0.5 + blend[1])
                            best = dict(row, cx=x, cy=y, radius=radius, alpha=blend[0],
                                        fraction=blend[1], support=blend[2], points=blend[3])
            accepted.append(best)
    return accepted


def _suppress_duplicate_white_layers(accepted, width, height):
    """Suppress duplicate physical circle edges so opacity is never reversed twice."""
    layers = []
    for row in sorted(accepted, key=lambda item: item['score'], reverse=True):
        occupied = np.zeros((height, width), np.uint8)
        for prior in layers:
            if abs(prior['alpha'] - row['alpha']) < 0.065:
                pts = np.rint(prior['points']).astype(int)
                occupied[np.clip(pts[:, 1], 0, height - 1), np.clip(pts[:, 0], 0, width - 1)] = 1
        occupied = cv2.dilate(occupied, np.ones((3, 3), np.uint8))
        pts = np.rint(row['points']).astype(int)
        if np.mean(occupied[np.clip(pts[:, 1], 0, height - 1), np.clip(pts[:, 0], 0, width - 1)]) > 0.40:
            continue
        if all(np.hypot(row['cx'] - prior['cx'], row['cy'] - prior['cy']) > 2
               or abs(row['radius'] - prior['radius']) > 1.5 for prior in layers):
            layers.append(row)
        if len(layers) == 16:
            break
    return layers


def _detect_white_layers(observed, config=DEFAULT_WHITE_CIRCLE_CONFIG):
    """Find repeated circular edges with consistent white blending."""
    height, width = observed.shape[:2]
    side = min(height, width)
    obs_f = observed.astype(np.float64)
    arcs = _collect_unique_arcs(observed.min(axis=2), width, height)
    candidates = []
    for fit in _fit_circles_batch(arcs):
        if fit is None:
            continue
        cx, cy, radius, error, coverage = fit
        if not (max(3, side * 0.06) <= radius <= side * 1.7
                and coverage >= config.min_arc_coverage_deg
                and error <= config.max_arc_fit_error
                and -width <= cx <= 2 * width and -height <= cy <= 2 * height):
            continue
        blend = _white_boundary_blend(obs_f, cx, cy, radius, config=config)
        if blend is None:
            continue
        alpha, fraction, support, support_xy = blend
        score = support * (0.5 + fraction) / (1 + error)
        row = dict(cx=cx, cy=cy, radius=radius, alpha=alpha,
                   fraction=fraction, support=support, score=score, points=support_xy)
        duplicate = next((p for p in candidates if np.hypot(cx - p['cx'], cy - p['cy']) < 1.7
                          and abs(radius - p['radius']) < 1.3), None)
        if duplicate is None:
            candidates.append(row)
        elif score > duplicate['score']:
            duplicate.update(row)
    groups = _cluster_circle_candidates(candidates, side)
    accepted = _refine_group_centers(obs_f, groups, config)
    return _suppress_duplicate_white_layers(accepted, width, height)


def _smooth_alpha_mode(vals, bin_step, bin_top):
    """Return the 3-bin smoothed histogram mode center for alpha samples."""
    hist, bins = np.histogram(vals, bins=np.arange(0.0, bin_top, bin_step))
    idx = (int(np.argmax(hist[:-2] + hist[1:-1] + hist[2:])) + 1) if len(hist) >= 3 else int(np.argmax(hist))
    return 0.5 * (bins[idx] + bins[idx + 1])


def _eval_cv_circle(obs_f, cx, cy, radius, cfg, min_fraction=None, min_support=10):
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
        ys, xs = slice(max(0, -oy), height - max(0, oy)), slice(max(0, -ox), width - max(0, ox))
        yt, xt = slice(max(0, oy), height - max(0, -oy)), slice(max(0, ox), width - max(0, -ox))
        edge = mask[ys, xs] & ~mask[yt, xt]
        if edge.any():
            pairs_in.append(obs_f[ys, xs][edge])
            pairs_out.append(obs_f[yt, xt][edge])
    if not pairs_in:
        return None
    pin, pout = np.vstack(pairs_in), np.vstack(pairs_out)
    n_total = len(pin)
    denom = 255.0 - pout
    d_min = denom.min(axis=1)
    usable = d_min > 8.0
    n_usable = int(usable.sum())
    if n_usable < min_support:
        return None
    pin, pout, denom, d_min = pin[usable], pout[usable], denom[usable], d_min[usable]
    diff = pin - pout
    ratio = diff / denom
    a, spread = _median_ptp_axis(ratio, axis=1)
    q_sp = np.minimum(0.10, 1.5 / d_min)
    q_cl = np.minimum(0.06, 1.2 / d_min)
    consistent = (
        (a >= 12.0 / 255.0) & (a < cfg.max_white_opacity)
        & (spread < cfg.max_channel_spread + q_sp) & (diff.min(axis=1) >= 1.0)
    )
    if int(consistent.sum()) < max(6, min_support - 2):
        return None
    bin_top = max(0.901, cfg.max_white_opacity + 0.051)
    mode = _smooth_alpha_mode(a[consistent], 0.02, bin_top)
    cluster = consistent & (np.abs(a - mode) < 0.035 + q_cl)
    support = int(cluster.sum())
    fraction = support / len(a)
    min_f = cfg.min_boundary_fraction if min_fraction is None else min_fraction
    if support < min_support or fraction < min_f:
        return None
    overshoot = float((diff.min(axis=1) < 0).mean())
    alpha_bgr = np.clip(np.median(ratio[cluster], axis=0), 0.0, cfg.max_white_opacity).astype(np.float32)
    usable_ratio = n_usable / max(1, n_total)
    score = fraction * (0.55 + 0.45 * usable_ratio) - 1.5 * overshoot + 0.002 * support
    return score, _fast_median_1d(a[cluster]), alpha_bgr, fraction, support, overshoot, mask


def _circle_result_dict(res, cx, cy, r_try):
    """Pack `_eval_cv_circle` tuple into a refined-layer dictionary."""
    return {
        'score': res[0], 'cx': cx, 'cy': cy, 'radius': r_try,
        'alpha': res[1], 'alpha_bgr': res[2], 'fraction': res[3],
        'support': res[4], 'overshoot': res[5], 'mask': res[6],
    }


def _snap_circle_to_grid(obs_f, row, scale, span, cfg, min_f, max_overshoot):
    """Search local integer `(cx, cy, r)` neighborhood around one coarse circle."""
    gx, gy, gr = round(row['cx'] / scale), round(row['cy'] / scale), round(row['radius'] / scale)
    best = None
    for dx in range(-span, span + 1):
        for dy in range(-span, span + 1):
            for dr in range(-2, 3):
                r_try = gr + dr
                if r_try < 3:
                    continue
                res = _eval_cv_circle(obs_f, gx + dx, gy + dy, r_try, cfg, min_fraction=min_f)
                if res is not None and (best is None or res[0] > best['score']):
                    best = _circle_result_dict(res, gx + dx, gy + dy, r_try)
    return best if (best is not None and best['overshoot'] <= max_overshoot) else None


def _align_concentric_centers(obs_f, refined, cfg, min_f, max_overshoot):
    """Align nearby circles to confirmed multi-layer concentric centers."""
    center_counts = Counter((item['cx'], item['cy']) for item in refined)
    strong_centers = [center for center, count in center_counts.items() if count >= 2]
    if not strong_centers:
        return
    for i, item in enumerate(refined):
        for scx, scy in strong_centers:
            if (item['cx'], item['cy']) != (scx, scy) and np.hypot(item['cx'] - scx, item['cy'] - scy) <= 3.0:
                for dr in (-1, 0, 1):
                    r_try = item['radius'] + dr
                    if r_try < 3 or any(
                        j != i and np.hypot(other['cx'] - scx, other['cy'] - scy) <= 2 and abs(other['radius'] - r_try) <= 2
                        for j, other in enumerate(refined)
                    ):
                        continue
                    res = _eval_cv_circle(obs_f, scx, scy, r_try, cfg, min_fraction=min_f)
                    if res is not None and res[0] > item['score'] and res[5] <= max_overshoot:
                        item = _circle_result_dict(res, scx, scy, r_try)
                        refined[i] = item


def _complete_harmonic_rings(obs_f, refined, cfg, washed_out, max_overshoot, max_rad):
    """Probe harmonic radii `(r, 2r, ...)` at confirmed centers for missed rings."""
    by_center = {}
    for item in refined:
        by_center.setdefault((item['cx'], item['cy']), []).append(item)
    min_harm_frac = 0.24 if washed_out else 0.32
    min_harm_sup = 7 if washed_out else 14
    harm_ov = max(max_overshoot, 0.22)
    harmonic_add = []
    for (cx, cy), group in by_center.items():
        radii = sorted(item['radius'] for item in group)
        if len(radii) >= 2:
            diffs = [b - a for a, b in zip(radii, radii[1:]) if b - a >= 5]
            step = min(diffs + [radii[0]]) if diffs else radii[0]
            probe_radii = [k * step for k in range(1, 6)]
            if step >= 12:
                half_step = step // 2
                probe_radii.extend(k * half_step for k in range(1, 9))
        elif radii[0] >= 7 and group[0]['fraction'] >= 0.32:
            r0 = radii[0]
            probe_radii = [r0 // 2, 2 * r0, 3 * r0, 4 * r0]
        else:
            continue
        existing_r = set(radii)
        for r_try in probe_radii:
            if r_try < 5 or r_try > max_rad or any(abs(r_try - er) <= 2 for er in existing_r):
                continue
            res = _eval_cv_circle(obs_f, cx, cy, r_try, cfg, min_fraction=min_harm_frac, min_support=min_harm_sup)
            if res is not None and res[4] >= min_harm_sup and res[5] <= harm_ov:
                harmonic_add.append(_circle_result_dict(res, cx, cy, r_try))
                existing_r.add(r_try)
    refined.extend(harmonic_add)


@lru_cache(maxsize=64)
def _step_circle_templates(r):
    """Return cached 4-direction cv2.circle boundary templates and combined border mask."""
    sz = 2 * r + 3
    m = np.zeros((sz, sz), np.uint8)
    cv2.circle(m, (r + 1, r + 1), r, 1, -1)
    mb = m > 0
    txp = np.zeros((sz, sz), np.float32); txp[:, 1:] = mb[:, 1:] & ~mb[:, :-1]
    txn = np.zeros((sz, sz), np.float32); txn[:, :-1] = mb[:, :-1] & ~mb[:, 1:]
    typ = np.zeros((sz, sz), np.float32); typ[1:, :] = mb[1:, :] & ~mb[:-1, :]
    tyn = np.zeros((sz, sz), np.float32); tyn[:-1, :] = mb[:-1, :] & ~mb[1:, :]
    return txp, txn, typ, tyn, txp + txn + typ + tyn


def _white_step_edge_maps(obs_f, cfg):
    """Build 4-direction binary maps of neutral positive white-blend pixel steps."""
    def _pair_map(a_arr, b_arr):
        denom = 255.0 - a_arr
        d_min = denom.min(axis=2)
        diff = b_arr - a_arr
        ok = (d_min > 8.0) & (diff.min(axis=2) >= 1.0)
        al, sp = _median_ptp_axis(diff / np.maximum(denom, 1.0), axis=2)
        q_sp = np.minimum(0.10, 1.5 / np.maximum(d_min, 1.0))
        return ok & (al >= 14.0 / 255.0) & (al < cfg.max_white_opacity) & (sp < cfg.max_channel_spread + q_sp)

    h, w = obs_f.shape[:2]
    sxp = np.zeros((h, w), np.float32); sxp[:, 1:] = _pair_map(obs_f[:, :-1], obs_f[:, 1:])
    sxn = np.zeros((h, w), np.float32); sxn[:, :-1] = _pair_map(obs_f[:, 1:], obs_f[:, :-1])
    syp = np.zeros((h, w), np.float32); syp[1:, :] = _pair_map(obs_f[:-1, :], obs_f[1:, :])
    syn = np.zeros((h, w), np.float32); syn[:-1, :] = _pair_map(obs_f[1:, :], obs_f[:-1, :])
    return sxp, sxn, syp, syn


def _scan_white_step_circles(obs_f, cfg, washed_out):
    """Detect exact cv2.circle boundaries via directed achromatic white-step matching."""
    h, w = obs_f.shape[:2]
    side = min(h, w)
    if side < 12:
        return []
    r_min, r_max = max(5, round(side * 0.12)), min(round(max(h, w) * 1.15), 48)
    if r_max < r_min:
        return []
    sxp, sxn, syp, syn = _white_step_edge_maps(obs_f, cfg)
    if float(sxp.sum() + sxn.sum() + syp.sum() + syn.sum()) < 20.0:
        return []
    pad = min(r_max, max(h, w) // 2 + 4)
    padded = [cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0) for m in (sxp, sxn, syp, syn)]
    in_im = cv2.copyMakeBorder(np.ones((h, w), np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    cands = []
    min_h, min_fr = (10.0, 0.25) if washed_out else (13.0, 0.34)
    for r in range(r_min, r_max + 1):
        txp, txn, typ, tyn, t_all = _step_circle_templates(r)
        if txp.shape[0] > padded[0].shape[0] or txp.shape[1] > padded[0].shape[1]:
            break
        hits = sum(cv2.matchTemplate(pm, tm, cv2.TM_CCORR) for pm, tm in zip(padded, (txp, txn, typ, tyn)))
        tot = cv2.matchTemplate(in_im, t_all, cv2.TM_CCORR)
        frac = hits / np.maximum(tot, 1.0)
        ok = (hits >= min_h) & (tot >= 16.0) & (frac >= min_fr)
        if not np.any(ok):
            continue
        sc = np.where(ok, frac * np.sqrt(np.maximum(hits, 0.0)), 0.0)
        pys, pxs = np.where((sc > 0) & (sc == cv2.dilate(sc, np.ones((5, 5), np.uint8))))
        for py, px in zip(pys, pxs):
            cands.append((float(sc[py, px]), int(px) - pad + r + 1, int(py) - pad + r + 1, r))
    cands.sort(reverse=True)
    verified = []
    min_vf, min_vs = (0.26, 10) if washed_out else (0.36, 12)
    for _, cx, cy, r in cands[:28]:
        if any(np.hypot(cx - v['cx'], cy - v['cy']) <= 2 and abs(r - v['radius']) <= 2 for v in verified):
            continue
        res = _eval_cv_circle(obs_f, cx, cy, r, cfg, min_fraction=min_vf, min_support=min_vs)
        if res is not None and res[5] <= 0.22:
            verified.append(_circle_result_dict(res, cx, cy, r))
    return verified


def _append_white_step_hits(obs_f, sample, scale, refined, cfg, washed_out, max_ov, max_rad):
    """Supplement refined layers with directed white-step matched circles when needed."""
    h, w = obs_f.shape[:2]
    side = min(h, w)
    if not (max(h, w) <= 84 or refined or washed_out):
        return
    step_obs = obs_f if scale == 1 else sample.astype(np.float32)
    step_hits = _scan_white_step_circles(step_obs, cfg, washed_out)
    if scale < 1.0:
        native_hits = []
        for hi in step_hits:
            nx, ny, nr = round(hi['cx'] / scale), round(hi['cy'] / scale), round(hi['radius'] / scale)
            res = _eval_cv_circle(obs_f, nx, ny, nr, cfg, min_fraction=0.26)
            if res is not None and res[5] <= 0.22:
                native_hits.append(_circle_result_dict(res, nx, ny, nr))
        step_hits = native_hits
    confirmed_base = len(refined) >= 2
    added = False
    for sh in step_hits:
        if any(np.hypot(sh['cx'] - r['cx'], sh['cy'] - r['cy']) <= 2 and abs(sh['radius'] - r['radius']) <= 2 for r in refined):
            continue
        neutral = float(sh['alpha_bgr'].min() / max(float(sh['alpha_bgr'].max()), 1e-6))
        if confirmed_base:
            keep = sh['fraction'] >= 0.42 and sh['support'] >= 24 and sh['overshoot'] <= 0.16 and neutral >= 0.72
        elif washed_out:
            keep = sh['radius'] >= side * 0.22 and sh['fraction'] >= 0.34 and sh['support'] >= 14 and sh['overshoot'] <= 0.12 and neutral >= 0.72
        else:
            keep = sh['fraction'] >= 0.50 and sh['support'] >= 26 and sh['overshoot'] <= 0.21 and neutral >= 0.74
        if keep:
            refined.append(sh)
            added = True
    if (added or step_hits) and refined:
        _complete_harmonic_rings(obs_f, refined, cfg, washed_out, max_ov, max_rad)


def _dedup_refined_circles(items, height, width):
    """Deduplicate Stage-1 circles geometrically and suppress overlapping Stage-2 step aliases."""
    cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    dedup, bms = [], []
    for item in sorted(
        items,
        key=lambda d: (not d.get('_from_step', False), d['fraction'] - d['overshoot'], d['support']),
        reverse=True,
    ):
        from_step = item.pop('_from_step', False)
        if any(np.hypot(item['cx'] - p['cx'], item['cy'] - p['cy']) <= 2 and abs(item['radius'] - p['radius']) <= 1 for p in dedup):
            continue
        u = item['mask'].astype(np.uint8)
        bm = (u & (1 - cv2.erode(u, cross3, borderType=cv2.BORDER_CONSTANT, borderValue=1))) > 0
        if from_step and bm.any():
            occ = np.zeros((height, width), np.uint8)
            has_sim = False
            for prior, p_dil in zip(dedup, bms):
                if abs(prior['alpha'] - item['alpha']) < 0.075:
                    occ |= p_dil
                    has_sim = True
            if has_sim and float(occ[bm].mean()) > 0.30:
                continue
        dedup.append(item)
        bms.append(cv2.dilate(bm.astype(np.uint8), k3))
    return dedup


def _refine_white_layers(observed, layers, scale, cfg, washed_out, sample=None):
    """Snap coarse circle candidates onto exact native-res cv2.circle boundaries."""
    obs_f = observed.astype(np.float32)
    height, width = obs_f.shape[:2]
    max_rad = round(max(height, width) * 1.7)
    min_f = min(cfg.min_boundary_fraction, 0.16)
    max_overshoot = 0.22 if washed_out else 0.16
    span = 3 if washed_out else 2
    refined = []
    if layers:
        refined = [b for b in (_snap_circle_to_grid(obs_f, row, scale, span, cfg, min_f, max_overshoot) for row in layers) if b]
        _align_concentric_centers(obs_f, refined, cfg, min_f, max_overshoot)
        _complete_harmonic_rings(obs_f, refined, cfg, washed_out, max_overshoot, max_rad)
    n_stage1 = len(refined)
    _append_white_step_hits(obs_f, sample if sample is not None else observed, scale, refined, cfg, washed_out, max_overshoot, max_rad)
    for item in refined[n_stage1:]:
        item['_from_step'] = True

    center_counts = Counter((item['cx'], item['cy']) for item in refined)
    clean_refined = [
        item for item in refined
        if not (center_counts[(item['cx'], item['cy'])] == 1 and item['fraction'] < 0.85
                and float(item['alpha_bgr'].min() / max(float(item['alpha_bgr'].max()), 1e-6)) < 0.62)
    ]
    return _dedup_refined_circles(clean_refined, height, width)


@lru_cache(maxsize=1)
def _flare_templates():
    """Precompute r=2 (13px) and r=1 (5px '+') flare interior offsets and boundary pairs."""
    templates = []
    for rad in (2, 1):
        size, mid = 2 * rad + 5, rad + 2
        disc = np.zeros((size, size), np.uint8)
        cv2.circle(disc, (mid, mid), rad, 1, -1)
        in_pts = np.argwhere(disc > 0) - mid
        pairs = np.array([
            (dy, dx, dy + oy, dx + ox)
            for dy, dx in in_pts
            for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if disc[mid + dy + oy, mid + dx + ox] == 0
        ], dtype=np.int32)
        templates.append((rad, in_pts, pairs))
    return tuple(templates)


def _inb_mask_1d(start, limit, length):
    """Return boolean mask of length `length` where `start + idx` lies in `[0, limit)`."""
    mask = np.ones(length, bool)
    if start < 0:
        mask[:-start] = False
    if start + length > limit:
        mask[limit - start:] = False
    return mask


def _scan_flare_grid(out, rad, pairs, cfg):
    """Vectorized grid scan returning candidate centers and boundary arrays for small white flares."""
    height, width = out.shape[:2]
    is_cross = rad == 1
    cy_off = 0 if is_cross else rad
    gh, gw = (height, width) if is_cross else (height - 2 * rad, width - 2 * rad)
    if gh <= 0 or gw <= 0:
        return None
    pad = 2 if is_cross else 1
    out_pad = np.zeros((height + 2 * pad, width + 2 * pad, 3), dtype=out.dtype)
    out_pad[pad:pad + height, pad:pad + width] = out
    n_p = len(pairs)
    pin_all = np.empty((gh, gw, n_p, 3), dtype=np.float32)
    pout_all = np.empty((gh, gw, n_p, 3), dtype=np.float32)
    inb_all = np.zeros((gh, gw, n_p), dtype=bool)
    for k, (dy, dx, ny, nx) in enumerate(pairs):
        pin_all[:, :, k, :] = out_pad[cy_off + dy + pad:cy_off + dy + pad + gh, cy_off + dx + pad:cy_off + dx + pad + gw]
        pout_all[:, :, k, :] = out_pad[cy_off + ny + pad:cy_off + ny + pad + gh, cy_off + nx + pad:cy_off + nx + pad + gw]
        inb_all[:, :, k] = (
            (_inb_mask_1d(cy_off + dy, height, gh) & _inb_mask_1d(cy_off + ny, height, gh))[:, None]
            & (_inb_mask_1d(cy_off + dx, width, gw) & _inb_mask_1d(cy_off + nx, width, gw))[None, :]
        )
    denom = 255.0 - pout_all
    usable = inb_all & (denom.min(axis=-1) > 10.0)
    n_usable = usable.sum(axis=-1)
    min_pairs, min_frac = (4, 0.60) if is_cross else (12, 0.70)
    if not np.any(n_usable >= min_pairs):
        return None
    diff = pin_all - pout_all
    pa_all, ps_all = _median_ptp_axis(diff / np.where(usable[..., None], denom, 1.0), axis=-1)
    max_a, spread_pad = (0.99, 0.08) if is_cross else (cfg.max_white_opacity, 0.06)
    ok_all = usable & (pa_all >= 0.08) & (pa_all <= max_a) & (ps_all < cfg.max_channel_spread + spread_pad) & (diff.min(axis=-1) >= 4.0)
    cys, cxs = np.where((n_usable >= min_pairs) & (ok_all.sum(axis=-1) / np.maximum(n_usable, 1) >= min_frac))
    return cys, cxs, usable, pa_all, ok_all, pin_all, pout_all, min_frac, cy_off


def _verify_flare_candidate(out, in_pts, cy, cx, pa_arr, ok, pin_arr, pout_arr, min_frac, cfg):
    """Run mode clustering, underflow safety, and residual reduction checks for one small flare."""
    height, width = out.shape[:2]
    ys, xs = cy + in_pts[:, 0], cx + in_pts[:, 1]
    keep = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
    ys, xs = ys[keep], xs[keep]
    if len(ys) < 2:
        return None
    hist, bins = np.histogram(pa_arr[ok], bins=np.arange(0, 1.001, 0.04))
    idx_h = int(np.argmax(hist))
    inliers = ok & (np.abs(pa_arr - 0.5 * (bins[idx_h] + bins[idx_h + 1])) < 0.08)
    if inliers.mean() < min_frac:
        return None
    a_med = _fast_median_1d(pa_arr[inliers])
    err_before = float(np.mean(np.abs(pin_arr - pout_arr)))
    if a_med <= cfg.max_white_opacity:
        T = 1.0 - a_med
        if np.any((out[ys, xs] - 255.0 * a_med) / T < cfg.underflow_floor):
            return None
        rest_edge = np.clip((pin_arr - 255.0 * a_med) / T, 0, 255)
        err_after = float(np.mean(np.abs(rest_edge - pout_arr)))
        if err_after >= err_before * 0.78:
            return None
        return float(inliers.mean()) + (err_before - err_after) / 40.0, a_med, ys, xs, None
    if inliers.mean() < 0.72 or len(pout_arr) < 4:
        return None
    fill = np.median(pout_arr, axis=0)
    err_after = float(np.mean(np.abs(fill[None, :] - pout_arr)))
    return (float(inliers.mean()) + (err_before - err_after) / 40.0, a_med, ys, xs, fill) if err_after < err_before * 0.50 else None


def _remove_small_white_flares(img_f, cfg):
    """Remove small r=2 (13px) and r=1 (5px '+' cross) synthetic white flare spots."""
    height, width = img_f.shape[:2]
    out = img_f.copy()
    if min(height, width) < 7:
        return out
    templates = _flare_templates()
    for _ in range(3):
        found = []
        for rad, in_pts, pairs in templates:
            scan = _scan_flare_grid(out, rad, pairs, cfg)
            if scan is None:
                continue
            cys, cxs, usable, pa_all, ok_all, pin_all, pout_all, min_frac, cy_off = scan
            for iy, ix in zip(cys, cxs):
                u = usable[iy, ix]
                cand = _verify_flare_candidate(
                    out, in_pts, int(iy) + cy_off, int(ix) + cy_off,
                    pa_all[iy, ix, u].astype(np.float64), ok_all[iy, ix, u],
                    pin_all[iy, ix, u], pout_all[iy, ix, u], min_frac, cfg,
                )
                if cand is not None:
                    found.append(cand)
        if not found:
            break
        found.sort(key=lambda item: item[0], reverse=True)
        used = np.zeros((height, width), bool)
        applied = 0
        for _, a_med, ys, xs, fill in found:
            if np.any(used[ys, xs]):
                continue
            if fill is not None:
                out[ys, xs] = fill
            else:
                rest = (out[ys, xs] - 255.0 * a_med) / (1.0 - a_med)
                if np.any(rest < cfg.underflow_floor):
                    continue
                out[ys, xs] = np.clip(rest, 0, 255)
            used[ys, xs] = True
            applied += 1
        if applied == 0:
            break
    return out


def _secondary_white_layers(base, all_layers):
    """Append secondary or standalone bright circular layers alongside base layers."""
    chosen_ids = {id(row) for row in base}
    selected = list(base)
    for row in all_layers:
        if id(row) not in chosen_ids and ((row['fraction'] >= 0.40 and row['support'] >= 28) or (row['fraction'] >= 0.60 and row['support'] >= 18)):
            selected.append(row)
    return selected


def _has_harmonic_white_partner(obs_f, row, scale, cfg):
    """Verify whether a solo candidate disc has an exact concentric harmonic partner ring."""
    gx, gy, gr = round(row['cx'] / scale), round(row['cy'] / scale), round(row['radius'] / scale)
    max_rad = round(max(obs_f.shape[:2]) * 1.7)
    for r_try in (2 * gr, gr // 2, 3 * gr):
        if r_try < 5 or r_try > max_rad or abs(r_try - gr) < 4:
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                res = _eval_cv_circle(obs_f, gx + dx, gy + dy, r_try, cfg, min_fraction=0.50)
                if res is not None and res[4] >= 14 and res[5] <= 0.08:
                    return True
    return False


def _select_white_layers(sample, cfg, *, observed=None, scale=1.0):
    """Select concentric glare pairs, harmonic/solo discs, secondary discs, or washed-out discs."""
    sh, sw = sample.shape[:2]
    side = min(sh, sw)
    washed_out = cfg.washed_out_floor < 256.0 and float(np.percentile(sample.min(axis=2), 5)) >= cfg.washed_out_floor
    if not cfg.allow_secondary_discs and not washed_out:
        all_layers = _detect_white_layers(sample, config=cfg)
    else:
        min_peak = min(cfg.min_group_peak_fraction, 0.20) if washed_out else cfg.min_group_peak_fraction
        all_layers = _detect_white_layers(sample, config=replace(cfg, require_concentric_pair=False, min_group_peak_fraction=min_peak))
    qualified = [
        row for row in all_layers
        if np.clip((row['fraction'] - 0.25) / cfg.full_removal_fraction_span, 0, 1) >= cfg.min_certainty
    ]
    qual_ids = {id(row) for row in qualified}
    center_tol, min_outer_r = max(2.5, side * 0.06), max(8.0, side * 0.10)
    concentric = [
        row for row in all_layers
        if row['fraction'] >= 0.22 and any(
            other is not row and other['fraction'] >= 0.22
            and (id(row) in qual_ids or id(other) in qual_ids)
            and np.hypot(row['cx'] - other['cx'], row['cy'] - other['cy']) <= center_tol
            and abs(row['radius'] - other['radius']) > 1.5
            and max(row['radius'], other['radius']) >= min_outer_r
            for other in all_layers
        )
    ]
    high_conf_solo = [r for r in all_layers if r['fraction'] >= 0.70 and r['support'] >= 40 and r['radius'] >= side * 0.18] if cfg.allow_secondary_discs else []
    harmonic_solo = []
    if not concentric and not high_conf_solo and cfg.allow_secondary_discs:
        obs_f = (sample if observed is None else observed).astype(np.float32)
        harmonic_solo = [r for r in all_layers if r['fraction'] >= 0.50 and r['support'] >= 25 and _has_harmonic_white_partner(obs_f, r, scale, cfg)]
    if concentric:
        layers = _secondary_white_layers(concentric, all_layers) if cfg.allow_secondary_discs else list(concentric)
    elif high_conf_solo or harmonic_solo:
        layers = _secondary_white_layers(high_conf_solo or harmonic_solo, all_layers)
    elif not cfg.require_concentric_pair:
        layers = qualified
    elif washed_out:
        layers = [r for r in all_layers if r['radius'] >= side * 0.22 and r['support'] >= 18 and r['fraction'] >= max(cfg.min_boundary_fraction, 0.25)]
    else:
        layers = []
    return layers, washed_out


def _filter_accepted_circles(refined, cfg, washed_out):
    """Apply concentric, solo, and strong non-concentric multi-disc acceptance gates."""
    has_conc = any(v >= 2 for v in Counter((i['cx'], i['cy']) for i in refined).values())
    if washed_out or not cfg.require_concentric_pair or has_conc:
        return refined
    if len(refined) < 2:
        ok = any(i['fraction'] >= 0.72 and i['overshoot'] <= 0.06 and i['support'] >= 40 for i in refined)
        return refined if ok else None
    strong = [
        i for i in refined
        if i['fraction'] >= 0.52 and i['support'] >= 28 and i['overshoot'] <= 0.21
        and float(i['alpha_bgr'].min() / max(float(i['alpha_bgr'].max()), 1e-6)) >= 0.74
    ]
    has_sharp = any(i['fraction'] >= 0.65 and i['overshoot'] <= 0.06 and i['support'] >= 28 for i in strong)
    has_two_big = sum(1 for i in strong if i['support'] >= 35 and i['fraction'] >= 0.52) >= 2
    return strong if (len(strong) >= 2 and (has_sharp or has_two_big)) else None


def _build_white_transmission(observed, layers, scale, cfg, washed_out, sample=None):
    """Build per-pixel transmission `T`, confidence map, and layer union mask."""
    height, width = observed.shape[:2]
    T = np.ones((height, width, 3), np.float32)
    confidence = np.zeros((height, width), np.float32)
    union = np.zeros((height, width), bool)
    if cfg.refine_exact_circle:
        refined = _refine_white_layers(observed, layers, scale, cfg, washed_out, sample=sample)
        if not refined:
            return None
        refined = _filter_accepted_circles(refined, cfg, washed_out)
        if not refined:
            return None
        for item in refined:
            sel = item['mask']
            T[sel] *= (1.0 - item['alpha_bgr'])[None, :]
            certainty = 1.0 if cfg.full_strength_inversion else float(np.clip((item['fraction'] - 0.25) / cfg.full_removal_fraction_span, 0, 1))
            confidence[sel] = np.maximum(confidence[sel], certainty)
            union |= sel
    else:
        for row in layers:
            certainty = float(np.clip((row['fraction'] - 0.25) / cfg.full_removal_fraction_span, 0, 1))
            mask = np.zeros((height, width), np.uint8)
            cv2.circle(mask, (round(row['cx'] / scale), round(row['cy'] / scale)), round(row['radius'] / scale), 1, -1)
            sel = mask > 0
            T[sel] *= 1 - row['alpha']
            confidence[sel] = np.maximum(confidence[sel], certainty)
            union |= sel
    return T, confidence, union


def _invert_white_layers(observed, T, confidence, cfg):
    """Invert white glare alpha blend with iterative underflow damping."""
    height, width = observed.shape[:2]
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
    possible = np.all(restored >= cfg.underflow_floor, axis=2) if cfg.refine_exact_circle else np.ones((height, width), bool)
    weight = confidence * damping
    mask = selected & (weight > 0) & possible
    out_f = obs.copy()
    out_f[mask] = obs[mask] * (1 - weight[mask, None]) + np.clip(restored, 0, 255)[mask] * weight[mask, None]
    return out_f


def _apply_global_white_veil(out_f, union, cfg):
    """Optionally lift uniform global white haze left outside detected discs."""
    height, width = out_f.shape[:2]
    if not (cfg.enable_global_veil and (~union).sum() >= max(5, height * width * 0.01)):
        return out_f
    floor = float(np.percentile(out_f.min(axis=2), 1))
    if not (cfg.min_veil_floor <= floor < cfg.max_veil_floor and floor > cfg.veil_target_black + 15.0):
        return out_f
    veil_alpha = min((floor - cfg.veil_target_black) / (255.0 - cfg.veil_target_black), cfg.max_veil_opacity)
    T_v = max(1.0 - veil_alpha, 1.0 / cfg.max_inverse_gain)
    return np.clip((out_f - 255.0 * (1.0 - T_v)) / T_v, 0, 255)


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
    layers, washed_out = _select_white_layers(sample, cfg, observed=observed, scale=scale)
    if not layers and not (cfg.refine_exact_circle and (max(height, width) <= 84 or washed_out)):
        return observed.copy()
    built = _build_white_transmission(observed, layers, scale, cfg, washed_out, sample=sample)
    if built is None:
        return observed.copy()
    T, confidence, union = built
    out_f = _invert_white_layers(observed, T, confidence, cfg)
    if cfg.remove_small_flares:
        out_f = _remove_small_white_flares(out_f, cfg)
    out_f = _apply_global_white_veil(out_f, union, cfg)
    return np.rint(out_f).astype(np.uint8)


def _dark_brightness_scale(observed):
    """Scale brightness gates cleanly on underexposed crops in [0.10, 1.0]."""
    p95 = float(np.percentile(observed.max(axis=2), 95))
    return float(np.clip(p95 / 120.0, 0.10, 1.0))


def _achromatic_step_edges(a, b, min_ch_d, min_hi, min_diff, t_min, t_max):
    """Detect adjacent 1px pairs with neutral multiplicative darkening inside [t_min, t_max]."""
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    b_dark = (a - b).min(axis=2) >= min_ch_d
    a_dark = (b - a).min(axis=2) >= min_ch_d
    step = (a_dark | b_dark) & (hi.mean(axis=2) >= min_hi) & ((hi - lo).mean(axis=2) >= min_diff)
    rat = (lo + 0.5) / np.maximum(hi, 1.0)
    rmed, rptp = _median_ptp_axis(rat, axis=2)
    q_tol = np.minimum(0.20, 0.07 + 1.2 / np.maximum(hi.min(axis=2), 4.0))
    ok = step & (rmed >= t_min) & (rmed <= t_max) & (rptp <= q_tol)
    return ok, b_dark, a_dark, rmed, hi


def _poisson_neumann_dct(gx, gy):
    """Solve zero-Neumann discrete Poisson equation for shadow step potential via 2D DCT."""
    h, w = gx.shape[0], gx.shape[1] + 1
    div = np.zeros((h, w), np.float32)
    div[:, :-1] -= gx
    div[:, 1:] += gx
    div[:-1, :] -= gy
    div[1:, :] += gy
    rhs_dct = cv2.dct(div)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    denom = (2.0 - 2.0 * np.cos(np.pi * yy / h)) + (2.0 - 2.0 * np.cos(np.pi * xx / w))
    denom[0, 0] = 1.0
    phi_dct = rhs_dct / denom
    phi_dct[0, 0] = 0.0
    return cv2.idct(phi_dct)


def _icm_refine_shadow_mask(f, mask0, T, *, lam_perim=0.11, cap_ratio=0.80, n_iter=12):
    """Refine initial Poisson shadow mask by minimizing restored log-TV via red-black ICM."""
    h, w = mask0.shape
    tau = float(-np.log(T))
    cap = float(cap_ratio * tau)
    L = np.log(f + 0.5)
    f_max = f.max(axis=2)
    oob_hard = (f_max + 0.5) / T > 262.0
    dist_out = cv2.distanceTransform((~mask0).astype(np.uint8), cv2.DIST_L2, 3)
    unary1 = np.where(oob_hard, 10.0 * cap, 0.0).astype(np.float32)
    unary1 += (np.clip(((f_max + 0.5) / T - 255.0) / 7.0, 0.0, 1.0) * (1.5 * cap)).astype(np.float32)
    unary1 += np.clip((dist_out - 4.0) * 0.05 * tau, 0.0, 0.45 * cap).astype(np.float32)
    M = (mask0 & ~oob_hard).astype(np.float32)
    yy, xx = np.indices((h, w))
    cb0 = ((yy + xx) & 1) == 0
    wh = np.clip(np.maximum(f_max[:, :-1], f_max[:, 1:]) / 12.0, 0.15, 1.0).astype(np.float32)
    wv = np.clip(np.maximum(f_max[:-1, :], f_max[1:, :]) / 12.0, 0.15, 1.0).astype(np.float32)
    nbrs = (
        ((slice(None), slice(1, None)), (slice(None), slice(None, -1)), wh),
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None)), wh),
        ((slice(1, None), slice(None)), (slice(None, -1), slice(None)), wv),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None)), wv),
    )
    for _ in range(n_iter):
        changed = False
        for cb in (cb0, ~cb0):
            c0, c1 = np.zeros((h, w), np.float32), unary1.copy()
            for sl_c, sl_n, w_e in nbrs:
                l_nb = L[sl_n] + tau * M[sl_n][..., None]
                d0 = np.minimum(np.max(np.abs(L[sl_c] - l_nb), axis=2), cap)
                d1 = np.minimum(np.max(np.abs((L[sl_c] + tau) - l_nb), axis=2), cap)
                m_nb = M[sl_n]
                c0[sl_c] += w_e * d0 + lam_perim * m_nb
                c1[sl_c] += w_e * d1 + lam_perim * (1.0 - m_nb)
            new_m = (c1 < c0).astype(np.float32)
            if (new_m[cb] != M[cb]).any():
                M[cb] = new_m[cb]
                changed = True
        if not changed:
            break
    n_c, lbl, stats, _ = cv2.connectedComponentsWithStats((M > 0.5).astype(np.uint8), connectivity=8)
    keep = np.zeros((h, w), bool)
    for c in range(1, n_c):
        area = stats[c, cv2.CC_STAT_AREA]
        if area >= 8 and ((lbl == c) & mask0).sum() >= max(4, 0.20 * area):
            keep |= lbl == c
    return keep


def _shadow_boundary_pairs(f, mask):
    """Collect 4-connected (inside, outside) BGR pairs along the boundary of `mask`."""
    h, w = mask.shape
    pin_l, pout_l = [], []
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        y0, y1 = max(0, dy), h + min(0, dy)
        x0, x1 = max(0, dx), w + min(0, dx)
        edge = mask[y0:y1, x0:x1] & ~mask[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        if edge.any():
            pin_l.append(f[y0:y1, x0:x1][edge])
            pout_l.append(f[y0 - dy:y1 - dy, x0 - dx:x1 - dx][edge])
    if not pin_l:
        return None, None
    return np.vstack(pin_l), np.vstack(pout_l)


def _score_shadow_mask(f, mask, t_init, s, cfg, t_min, t_max):
    """Fit zero-offset transmission T and measure physical boundary consistency."""
    area = float(mask.mean())
    if not (cfg.min_spot_area_fraction <= area <= 0.65):
        return None
    pin, pout = _shadow_boundary_pairs(f, mask)
    if pin is None or len(pin) < 14:
        return None
    n_bnd = len(pin)
    usable = pout.mean(axis=1) >= max(4.0, 10.0 * s)
    n_us = int(usable.sum())
    if n_us < 10:
        return None
    pu_in, pu_out = pin[usable], pout[usable]
    fit_tol = max(1.8, 6.0 * s)
    good = np.max(np.abs((pu_in + 0.5) - t_init * pu_out), axis=1) < fit_tol
    T = t_init
    for _ in range(3):
        if int(good.sum()) < 8:
            return None
        gi, go = pu_in[good], pu_out[good]
        T = float(np.sum((gi + 0.5) * go) / np.maximum(np.sum(go * go), 1.0))
        good = np.max(np.abs((pu_in + 0.5) - T * pu_out), axis=1) < fit_tol
    g_cnt = int(good.sum())
    if g_cnt < 8 or not (t_min <= T <= t_max):
        return None
    gi, go = pu_in[good], pu_out[good]
    t_ch = np.sum((gi + 0.5) * go, axis=0) / np.maximum(np.sum(go * go, axis=0), 1.0)
    ch_spread = float(t_ch.max() - t_ch.min())
    c_out = pu_out - pu_out.mean(axis=1, keepdims=True)
    col_cnt = int((good & (np.sum(c_out * c_out, axis=1) > max(4.0, 120.0 * s * s))).sum())
    go_y = go.mean(axis=1)
    tau = float(-np.log(T))
    cap = float(0.80 * tau)
    l_in, l_out = np.log(pu_in + 0.5), np.log(pu_out + 0.5)
    tv_b = float(np.mean(np.minimum(np.max(np.abs(l_in - l_out), axis=1), cap)))
    tv_a = float(np.mean(np.minimum(np.max(np.abs((l_in + tau) - l_out), axis=1), cap)))
    return dict(
        T=T, mask=mask, frac_all=g_cnt / n_bnd, frac_us=g_cnt / n_us,
        brighter=float(((pin - pout).mean(axis=1) > max(1.8, 5.0 * s)).mean()),
        oob=float(np.mean(np.any((f[mask] + 0.5) / T - 0.5 > cfg.restored_max_pixel, axis=1))),
        ch_spread=ch_spread, col_cnt=col_cnt, out_std=float(np.std(go)),
        out_span=float(np.percentile(go_y, 90) - np.percentile(go_y, 10)),
        g_cnt=g_cnt, tv_drop=(tv_b - tv_a) / max(cap, 0.1),
        tv_energy=float(n_us) * (tv_b - tv_a), area=area,
    )


def _accept_shadow_candidate(sc, dp, phi_jump, s, cfg):
    """Apply conservative physical acceptance gates to protect clean and ambiguous signs."""
    has_color = sc["col_cnt"] >= max(
        cfg.min_colored_boundary_pairs, int(cfg.min_colored_boundary_ratio * sc["g_cnt"])
    )
    strong_diverse = (
        sc["out_span"] >= max(16.0, 40.0 * s)
        and sc["ch_spread"] <= 0.015
        and sc["frac_all"] >= 0.50
        and sc["tv_drop"] >= 0.50
        and sc["col_cnt"] >= 3
    )
    max_chsp = max(cfg.max_channel_spread, 0.028) if s < 0.20 else cfg.max_channel_spread
    min_std = max(1.2, 7.0 * s) if s < 0.20 else max(3.0, 7.0 * s)
    return (
        dp >= cfg.min_potential_jump
        and phi_jump >= 0.35
        and sc["tv_drop"] >= cfg.min_tv_drop
        and sc["frac_all"] >= cfg.min_boundary_fraction
        and sc["frac_us"] >= max(cfg.min_boundary_fraction, 0.42)
        and sc["brighter"] <= cfg.max_brighter_ratio
        and sc["oob"] <= cfg.max_oob_ratio
        and sc["ch_spread"] <= max_chsp
        and sc["out_std"] >= min_std
        and (has_color or strong_diverse)
    )


def _evaluate_shadow_mode(f, phi, t0, dp, s, cfg, t_min, t_max):
    """Threshold Poisson potential at mode `t0`, refine with ICM, and validate."""
    p_lo = float(np.percentile(phi, 10))
    step_ref = min(dp, 1.0)
    best = None
    for lvl in (0.38, 0.52):
        m0 = phi >= (p_lo + lvl * step_ref)
        if not (cfg.min_spot_area_fraction <= float(m0.mean()) <= 0.65):
            continue
        m1 = _icm_refine_shadow_mask(f, m0, t0, lam_perim=0.11, cap_ratio=0.80, n_iter=12)
        sc = _score_shadow_mask(f, m1, t0, s, cfg, t_min, t_max)
        if sc is not None and abs(sc["T"] - t0) > 0.015:
            m2 = _icm_refine_shadow_mask(f, m1, sc["T"], lam_perim=0.11, cap_ratio=0.80, n_iter=6)
            sc2 = _score_shadow_mask(f, m2, sc["T"], s, cfg, t_min, t_max)
            if sc2 is not None and sc2["tv_drop"] >= sc["tv_drop"]:
                sc = sc2
        if sc is None:
            continue
        non_mask = ~sc["mask"]
        phi_jump = float(phi[sc["mask"]].mean() - phi[non_mask].mean()) if non_mask.any() else 0.0
        if not _accept_shadow_candidate(sc, dp, phi_jump, s, cfg):
            continue
        base_score = sc["tv_drop"] * (0.4 + 0.6 * sc["frac_all"]) - 1.5 * sc["brighter"] - 2.0 * sc["oob"]
        rank = base_score * (max(sc["tv_energy"], 1e-6) ** 0.25)
        sc["rank"] = rank
        if best is None or rank > best["rank"]:
            best = sc
    return best


def _detect_shadow_layer(sample, cfg, s):
    """Detect the dominant multiplicative dark shadow polygon via directed Poisson + ICM."""
    t_min = max(cfg.min_transmission, 1.0 / cfg.max_brightening_gain)
    t_max = cfg.max_transmission
    if t_min >= t_max:
        return None
    f = sample.astype(np.float32)
    min_hi, min_diff, min_ch_d = max(4.5, 14.0 * s), max(2.5, 9.0 * s), max(1.5, 4.0 * s)
    ok_x, bdx, adx, rmx, hix = _achromatic_step_edges(f[:, :-1], f[:, 1:], min_ch_d, min_hi, min_diff, t_min, t_max)
    ok_y, bdy, ady, rmy, hiy = _achromatic_step_edges(f[:-1, :], f[1:, :], min_ch_d, min_hi, min_diff, t_min, t_max)
    t_all = np.concatenate([rmx[ok_x], rmy[ok_y]])
    if len(t_all) < 10:
        return None
    bins = np.arange(max(0.05, t_min - 0.01), min(0.86, t_max + 0.025), 0.025)
    if len(bins) < 3:
        return None
    hist, edges = np.histogram(t_all, bins=bins)
    hist_s = hist[:-1] + hist[1:]
    best = None
    for idx in np.argsort(-hist_s)[:2]:
        if hist_s[idx] < 8:
            continue
        t0 = float(edges[idx + 1])
        tol_x = np.minimum(0.14, 0.045 + 0.8 / np.maximum(hix.min(axis=2), 4.0))
        tol_y = np.minimum(0.14, 0.045 + 0.8 / np.maximum(hiy.min(axis=2), 4.0))
        mx = ok_x & (np.abs(rmx - t0) <= tol_x)
        my = ok_y & (np.abs(rmy - t0) <= tol_y)
        if int(mx.sum()) + int(my.sum()) < 8:
            continue
        gx = np.where(mx & bdx, 1.0, np.where(mx & adx, -1.0, 0.0)).astype(np.float32)
        gy = np.where(my & bdy, 1.0, np.where(my & ady, -1.0, 0.0)).astype(np.float32)
        phi = _poisson_neumann_dct(gx, gy)
        dp = float(np.percentile(phi, 97) - np.percentile(phi, 10))
        if dp < min(0.48, cfg.min_potential_jump):
            continue
        cand = _evaluate_shadow_mode(f, phi, t0, dp, s, cfg, t_min, t_max)
        if cand is not None and (best is None or cand["rank"] > best["rank"]):
            best = cand
    return best


def _invert_shadow_pixels(observed, mask_full, T, cfg):
    """Invert neutral multiplicative darkening (pix + 0.5) / T - 0.5 safely."""
    out = observed.copy()
    if not mask_full.any():
        return out
    obs_f = observed.astype(np.float32)
    pix = obs_f[mask_full]
    p_min, p_max = pix.min(axis=1), pix.max(axis=1)
    ultra = (p_min < 0.5) & (p_max <= 4.0)
    if ultra.any():
        p_mean = pix[ultra].mean(axis=1, keepdims=True)
        w_ach = (0.35 * (1.0 - p_max[ultra] / 5.0))[:, None]
        pix = pix.copy()
        pix[ultra] = pix[ultra] * (1.0 - w_ach) + p_mean * w_ach
    rest = (pix + 0.5) / T - 0.5
    valid = np.all((rest >= cfg.restored_min_pixel) & (rest <= cfg.restored_max_pixel), axis=1)
    ys, xs = np.where(mask_full)
    out[ys[valid], xs[valid]] = np.clip(np.rint(rest[valid]), 0, 255).astype(np.uint8)
    return out


def remove_black_spots(observed, *, config=None, **overrides):
    """Reverse multiplicative dark shadow overlays in a BGR uint8 image, without resizing.

    Uses `BlackSpotConfig` settings (or keyword overrides) to detect directed
    achromatic step edges, reconstruct candidate shadow masks via Poisson
    integration and restored-TV ICM refinement, and invert verified shadows.
    The input is never modified.
    """
    cfg = _resolve_config(config, DEFAULT_BLACK_SPOT_CONFIG, overrides)
    height, width = observed.shape[:2]
    if min(height, width) < 8:
        return observed.copy()
    scale = min(1.0, 160 / max(height, width))
    sample = observed if scale == 1.0 else cv2.resize(
        observed, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_NEAREST,
    )
    s = _dark_brightness_scale(sample) if cfg.scale_for_dark_images else 1.0
    best = _detect_shadow_layer(sample, cfg, s)
    if best is None:
        return observed.copy()
    mask_full = best["mask"]
    if scale < 1.0:
        up_mask = cv2.resize(mask_full.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        refined = _icm_refine_shadow_mask(observed.astype(np.float32), up_mask, best["T"], n_iter=3)
        mask_full = refined if refined.any() else up_mask
    return _invert_shadow_pixels(observed, mask_full, best["T"], cfg)


@lru_cache(maxsize=1)
def _drop_kernel_bank():
    """Precompute blurred additive LINE_4 streak/drop kernels for dy in (5, 4, 6), dx in -6..6."""
    bank = {}
    for dy in (5, 4, 6):
        for dx in range(-6, 7):
            pad = 2
            mask = np.zeros((dy + 2 * pad + 1, abs(dx) + 2 * pad + 1), np.float32)
            cv2.line(mask, (pad + max(0, -dx), pad), (pad + max(0, -dx) + dx, pad + dy), 1.0, thickness=1, lineType=cv2.LINE_4)
            blurred = cv2.blur(mask, (3, 3), borderType=cv2.BORDER_CONSTANT)
            ys, xs = np.where(blurred > 1e-6)
            kernel = blurred[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            kh, kw = kernel.shape
            padded = np.zeros((kh + 2, kw + 2), np.float32)
            padded[1:-1, 1:-1] = kernel
            dy_k, dx_k = padded[1:, :] - padded[:-1, :], padded[:, 1:] - padded[:, :-1]
            m_y, m_x = np.abs(dy_k) > 0.05, np.abs(dx_k) > 0.05
            dk = np.concatenate([dy_k[m_y], dx_k[m_x]])
            k_zm = kernel - kernel.mean()
            ox = max(0, -dx)
            lm = np.zeros((dy + 1, abs(dx) + 1), np.uint8)
            cv2.line(lm, (ox, 0), (ox + dx, dy), 1, thickness=1, lineType=cv2.LINE_4)
            ly, lx = np.where(lm > 0)
            bank[(dx, dy)] = (
                kernel, padded, m_y, m_x, dk, k_zm, k_zm / (float(np.linalg.norm(k_zm)) + 1e-6),
                (ly.astype(np.int32), (lx - ox).astype(np.int32)), float(np.sqrt((kernel > 0.05).sum())),
            )
    return bank


def _estimate_drop_residual(img_f, k=None):
    """Estimate neutral additive bright excess above local elliptical opening."""
    h, w = img_f.shape[:2]
    if k is None:
        k = 13 if min(h, w) >= 64 else 11
    diff = img_f - cv2.morphologyEx(img_f, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    d_med, d_ptp = _median_ptp_axis(diff, axis=2)
    return np.where((d_ptp <= 24.0) | (img_f.max(axis=2) >= 214.0), np.maximum(d_med, 0.0), 0.0)


def _extract_drop_gradients(img_f, y, x, entry, full_grads=None):
    """Extract kernel-masked 3-channel image gradients and max intensities around `(y, x)`."""
    kernel, padded, m_y, m_x, dk_full, _, _ = entry
    kh, kw = kernel.shape
    h, w = img_f.shape[:2]
    y0, x0, y1, x1 = y - 1, x - 1, y + kh + 1, x + kw + 1
    if y0 >= 0 and x0 >= 0 and y1 <= h and x1 <= w:
        patch = img_f[y0:y1, x0:x1]
        if full_grads is not None:
            dy_full, dx_full, hi_y_full, hi_x_full = full_grads
            dim = np.concatenate([dy_full[y0:y1 - 1, x0:x1][m_y], dx_full[y0:y1, x0:x1 - 1][m_x]], axis=0)
            hi = np.concatenate([hi_y_full[y0:y1 - 1, x0:x1][m_y], hi_x_full[y0:y1, x0:x1 - 1][m_x]])
        else:
            dy_im, dx_im = patch[1:, :, :] - patch[:-1, :, :], patch[:, 1:, :] - patch[:, :-1, :]
            dim = np.concatenate([dy_im[m_y], dx_im[m_x]], axis=0)
            hi = np.concatenate([
                np.maximum(patch[1:, :, :], patch[:-1, :, :]).max(axis=2)[m_y],
                np.maximum(patch[:, 1:, :], patch[:, :-1, :]).max(axis=2)[m_x],
            ])
        return patch, padded, dk_full, dim, hi
    cy0, cx0, cy1, cx1 = max(0, y0), max(0, x0), min(h, y1), min(w, x1)
    if (cy1 - cy0) < 4 or (cx1 - cx0) < 3:
        return None
    patch = img_f[cy0:cy1, cx0:cx1]
    kp_c = padded[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    if kp_c.max() < 0.25:
        return None
    dy_k, dx_k = kp_c[1:, :] - kp_c[:-1, :], kp_c[:, 1:] - kp_c[:, :-1]
    my_c, mx_c = np.abs(dy_k) > 0.05, np.abs(dx_k) > 0.05
    dk = np.concatenate([dy_k[my_c], dx_k[mx_c]])
    if len(dk) < 8:
        return None
    dy_im, dx_im = patch[1:, :, :] - patch[:-1, :, :], patch[:, 1:, :] - patch[:, :-1, :]
    dim = np.concatenate([dy_im[my_c], dx_im[mx_c]], axis=0)
    hi = np.concatenate([
        np.maximum(patch[1:, :, :], patch[:-1, :, :]).max(axis=2)[my_c],
        np.maximum(patch[:, 1:, :], patch[:, :-1, :]).max(axis=2)[mx_c],
    ])
    return patch, kp_c, dk, dim, hi


def _fit_white_drop(img_f, y, x, entry, amp_range, min_inlier, max_ratio, full_grads=None):
    """Verify and fit an additive white drop template at `(y, x)` via 3-channel gradients."""
    extracted = _extract_drop_gradients(img_f, y, x, entry, full_grads=full_grads)
    if extracted is None:
        return None
    patch, kp_c, dk, dim, hi = extracted
    unclipped = hi < 214.0
    n_unc = int(unclipped.sum())
    if n_unc < 8:
        unclipped = hi < 250.0
        n_unc = int(unclipped.sum())
        if n_unc < 8:
            return None
    dk_u, dim_u = dk[unclipped], dim[unclipped]
    amplitude = _fast_median_1d(dim_u / dk_u[:, None])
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
    return dict(y=y, x=x, A=amplitude, score=inlier_frac * (1.0 - err_after / err_before),
                energy=(err_before - err_after) * n_unc, inlier=inlier_frac)


def _blur3_roi(mask, ry0, ry1, rx0, rx1):
    """Compute bit-exact 3x3 box blur with BORDER_REFLECT_101 on `mask[ry0:ry1, rx0:rx1]`."""
    h, w = mask.shape
    sub = mask[max(0, ry0 - 1):min(h, ry1 + 1), max(0, rx0 - 1):min(w, rx1 + 1)]
    top, bot = int(ry0 == 0), int(ry1 == h)
    left, right = int(rx0 == 0), int(rx1 == w)
    if top or bot or left or right:
        sub = cv2.copyMakeBorder(sub, top, bot, left, right, cv2.BORDER_REFLECT_101)
    return cv2.blur(sub, (3, 3))[1:-1, 1:-1]


def _incremental_drop_delta(mask, cur_blur, x0, y0, line_off, h, w):
    """Compute local blurred increment `dk_map` when OR-adding one LINE_4 drop at `(x0, y0)`."""
    ly, lx = line_off
    py, px = y0 + ly, x0 + lx
    inb = (py >= 0) & (py < h) & (px >= 0) & (px < w)
    if not np.any(inb):
        return None
    py, px = py[inb], px[inb]
    new_mask = mask[py, px] == 0.0
    if not np.any(new_mask):
        return None
    ry0, ry1 = max(0, int(py.min()) - 2), min(h, int(py.max()) + 3)
    rx0, rx1 = max(0, int(px.min()) - 2), min(w, int(px.max()) + 3)
    if ry1 - ry0 < 2 or rx1 - rx0 < 2:
        return None
    py_new, px_new = py[new_mask], px[new_mask]
    mask[py_new, px_new] = 1.0
    b_new = _blur3_roi(mask, ry0, ry1, rx0, rx1)
    mask[py_new, px_new] = 0.0
    dk_map = b_new - cur_blur[ry0:ry1, rx0:rx1]
    return (ry0, ry1, rx0, rx1, py_new, px_new, dk_map) if dk_map.max() >= 0.15 else None


def _fit_incremental_drop(
    cur_f, mask, cur_blur, x0, y0, line_off, amp_bounds, amp_fixed, min_inlier, max_ratio,
    *, min_pairs=6, min_underflow=-10.0, allow_fixed_fallback=False, res_p=None, min_res_ratio=0.0,
):
    """Verify and score adding one logical-OR LINE_4 drop at `(x0, y0)` against `cur_f`."""
    h, w = cur_f.shape[:2]
    delta = _incremental_drop_delta(mask, cur_blur, x0, y0, line_off, h, w)
    if delta is None:
        return None
    ry0, ry1, rx0, rx1, py_new, px_new, dk_map = delta
    patch = cur_f[ry0:ry1, rx0:rx1]
    dy_k, dx_k = dk_map[1:, :] - dk_map[:-1, :], dk_map[:, 1:] - dk_map[:, :-1]
    my, mx = np.abs(dy_k) > 0.05, np.abs(dx_k) > 0.05
    dk = np.concatenate([dy_k[my], dx_k[mx]])
    if len(dk) < min_pairs:
        return None
    dim = np.concatenate([(patch[1:, :, :] - patch[:-1, :, :])[my], (patch[:, 1:, :] - patch[:, :-1, :])[mx]], axis=0)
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
    dk_u, dim_u = dk[unc], dim[unc]
    a_est = _fast_median_1d(dim_u / dk_u[:, None])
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
    rest = patch[dk_map > 0.05] - a_use * dk_map[dk_map > 0.05, None]
    if float(rest.min()) < min_underflow or float((rest < -4.0).mean()) > 0.04:
        return None
    if min_res_ratio > 0.0 and res_p is not None and np.any(dk_map >= 0.22):
        core = dk_map >= 0.22
        if float(res_p[ry0:ry1, rx0:rx1][core].mean()) < min_res_ratio * float((a_use * dk_map[core]).mean()):
            return None
    return dict(x0=x0, y0=y0, A=a_use, score=inl * (1.0 - ratio), energy=(err_b - err_a) * n_unc,
                inl=inl, py_new=py_new, px_new=px_new, dk_map=dk_map, roi=(ry0, ry1, rx0, rx1))


def _rank_drop_kernels(res_pad, res_dil, pad_s1, bank, keys, ncc_thr, min_drops):
    """Shortlist candidate `(dx, dy)` drop kernels via normalized cross-correlation."""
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
        py, px = np.where(valid & (ncc == cv2.dilate(ncc, np.ones((5, 5), np.uint8))))
        if len(py) < min_drops:
            continue
        vals = ncc[py, px]
        top_idx = np.argpartition(-vals, min(12, len(vals)) - 1)[:min(12, len(vals))]
        k_cands.append((float(vals[top_idx].sum()) * area_w, key, py[top_idx] - pad_s1, px[top_idx] - pad_s1, vals[top_idx]))
    k_cands.sort(key=lambda item: -item[0])
    return k_cands


def _scan_drop_templates(img_f, res_pad, res_dil, pad_s1, bank, keys, ncc_thr, max_k, cfg, full_grads):
    """Score candidate streak kernels via NCC shortlist and 3-channel gradient fitting."""
    k_cands = _rank_drop_kernels(res_pad, res_dil, pad_s1, bank, keys, ncc_thr, cfg.min_drops)
    amp_bounds = (cfg.min_amplitude, cfg.max_amplitude)
    best_template = None
    for _, key, cand_y, cand_x, cand_v in k_cands[:max_k]:
        entry7 = bank[key][:7]
        order = np.argsort(-cand_v)
        hits, used, n_rem = [], [], len(order)
        for ii in order:
            if len(hits) + n_rem < cfg.min_drops:
                break
            n_rem -= 1
            y0_c, x0_c = int(cand_y[ii]), int(cand_x[ii])
            best_loc = None
            for oy in (0, -1, 1):
                for ox in (0, -1, 1):
                    fit = _fit_white_drop(img_f, y0_c + oy, x0_c + ox, entry7, amp_bounds,
                                          cfg.detect_min_inlier, cfg.detect_max_error_ratio, full_grads=full_grads)
                    if fit and (best_loc is None or fit['energy'] > best_loc['energy']):
                        best_loc = fit
                if best_loc and best_loc['inlier'] >= 0.90:
                    break
            if best_loc and all(abs(best_loc['y'] - u['y']) + abs(best_loc['x'] - u['x']) > 3 for u in used):
                hits.append(best_loc)
                used.append(best_loc)
        if len(hits) >= cfg.min_drops:
            amp_med = _fast_median_1d(np.array([f['A'] for f in hits]))
            cons = [f for f in hits if abs(f['A'] - amp_med) <= cfg.amplitude_tolerance]
            if len(cons) >= cfg.min_drops:
                rank_val = sum(f['energy'] for f in cons) * (0.5 + 0.5 * float(np.mean([f['inlier'] for f in cons])))
                cand = (rank_val, len(cons), sum(f['score'] for f in cons), key, amp_med)
                if best_template is None or cand[0] > best_template[0]:
                    best_template = cand
    return best_template


def _apply_incremental_drop(cur_f, mask, cur_blur, fit):
    """Subtract a fitted logical-OR drop from `cur_f` and update `mask` and `cur_blur` in place."""
    ry0, ry1, rx0, rx1 = fit['roi']
    cur_f[ry0:ry1, rx0:rx1] = np.clip(cur_f[ry0:ry1, rx0:rx1] - fit['A'] * fit['dk_map'][:, :, None], 0.0, 255.0)
    mask[fit['py_new'], fit['px_new']] = 1.0
    cur_blur[ry0:ry1, rx0:rx1] = _blur3_roi(mask, ry0, ry1, rx0, rx1)


def _peel_trial_sequence(img_f, entry, dx, cfg):
    """Peel up to 4 overlapping drops sequentially on a working copy for one template."""
    h, w = img_f.shape[:2]
    kernel, k_zm, line_off = entry[0], entry[5], entry[7]
    kh, kw = kernel.shape
    x_shift, y_shift = 1 + max(0, -dx), 1
    amp_bounds = (cfg.min_amplitude, cfg.max_amplitude)
    cur_f, mask, cur_blur, hits = img_f.copy(), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), []
    for _ in range(4):
        res_p = _estimate_drop_residual(cur_f)
        if float(res_p.max()) < 45.0:
            break
        rb = cv2.copyMakeBorder(res_p, kh, kh, kw, kw, cv2.BORDER_CONSTANT, value=0.0)
        corr = cv2.matchTemplate(rb, k_zm, cv2.TM_CCORR)
        py, px = np.where((corr == cv2.dilate(corr, np.ones((5, 5), np.uint8))) & (corr > 15.0))
        if len(py) == 0:
            break
        best_f = None
        for ii in np.argsort(-corr[py, px])[:8]:
            fy, fx = int(py[ii]) - kh, int(px[ii]) - kw
            ry0, ry1, rx0, rx1 = max(0, fy), min(h, fy + kh), max(0, fx), min(w, fx + kw)
            if ry1 <= ry0 or rx1 <= rx0 or float(res_p[ry0:ry1, rx0:rx1].max()) < 45.0:
                continue
            for oy in (0, -1, 1):
                for ox in (0, -1, 1):
                    fit = _fit_incremental_drop(
                        cur_f, mask, cur_blur, fx + x_shift + ox, fy + y_shift + oy, line_off,
                        amp_bounds, None, 0.35, 0.62,
                        min_pairs=6, min_underflow=-8.0, allow_fixed_fallback=False,
                        res_p=res_p, min_res_ratio=0.40,
                    )
                    if fit and (best_f is None or fit['energy'] > best_f['energy']):
                        best_f = fit
        if best_f is None:
            break
        _apply_incremental_drop(cur_f, mask, cur_blur, best_f)
        hits.append(best_f)
    return hits


def _scan_overlapping_drops(img_f, res, bank, keys, cfg):
    """Guarded Stage-1 fallback when diagonal/small-crop drops overlap without isolated pairs."""
    if float(res.max()) < 80.0:
        return None
    h, w = img_f.shape[:2]
    scored_keys = []
    for key in keys:
        kernel, k_norm = bank[key][0], bank[key][6]
        kh, kw = kernel.shape
        if kh > h + 8 or kw > w + 8:
            continue
        rb = cv2.copyMakeBorder(res, kh, kh, kw, kw, cv2.BORDER_CONSTANT, value=0.0)
        scored_keys.append((float(cv2.matchTemplate(rb, k_norm, cv2.TM_CCORR).max()), key))
    scored_keys.sort(key=lambda item: -item[0])
    best_template = None
    for _, key in scored_keys[:10]:
        hits = _peel_trial_sequence(img_f, bank[key], key[0], cfg)
        if len(hits) < cfg.min_drops:
            continue
        amp_med = _fast_median_1d(np.array([f['A'] for f in hits]))
        cons = [f for f in hits if abs(f['A'] - amp_med) <= cfg.amplitude_tolerance]
        if len(cons) < cfg.min_drops:
            continue
        inls = sorted((f['inl'] for f in cons), reverse=True)
        tot_score = sum(f['score'] for f in cons)
        if inls[0] >= 0.72 and (inls[1] >= 0.55 or (len(cons) >= 3 and inls[1] >= 0.45)) and tot_score >= 1.15:
            rank_val = sum(f['energy'] for f in cons) * (0.5 + 0.5 * float(np.mean(inls)))
            cand = (rank_val, len(cons), tot_score, key, amp_med)
            if best_template is None or cand[0] > best_template[0]:
                best_template = cand
    return best_template


def _peel_standard_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg, orig_res=None):
    """Iteratively peel standard isolated or newly exposed logical-OR white drops."""
    h, w = cur_f.shape[:2]
    kernel, k_zm, line_off = entry[0], entry[5], entry[7]
    kh, kw = kernel.shape
    pad_y, pad_x, x_shift, y_shift = kh, kw, 1 + max(0, -dx), 1
    peel_bounds = (amp_med - cfg.peel_amplitude_tolerance, amp_med + cfg.peel_amplitude_tolerance)
    total_applied = 0
    for _pass in range(cfg.max_passes + 2):
        res_p = _estimate_drop_residual(cur_f)
        if orig_res is not None:
            res_p = np.minimum(res_p, orig_res)
        if int((res_p > 15.0).sum()) < 6 or float(res_p.max()) < 22.0:
            break
        res_b = cv2.copyMakeBorder(res_p, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
        corr = cv2.matchTemplate(res_b, k_zm, cv2.TM_CCORR)
        cand_y, cand_x = np.where((corr == cv2.dilate(corr, np.ones((5, 5), np.uint8))) & (corr > 12.0))
        if len(cand_y) == 0:
            break
        applied = 0
        for idx in np.argsort(-corr[cand_y, cand_x]):
            fy, fx = int(cand_y[idx]) - pad_y, int(cand_x[idx]) - pad_x
            ry0_c, ry1_c, rx0_c, rx1_c = max(0, fy), min(h, fy + kh), max(0, fx), min(w, fx + kw)
            if ry1_c <= ry0_c or rx1_c <= rx0_c or float(res_p[ry0_c:ry1_c, rx0_c:rx1_c].max()) < 22.0:
                continue
            best_f = None
            for oy in (0, -1, 1):
                for ox in (0, -1, 1):
                    fit = _fit_incremental_drop(
                        cur_f, mask, cur_blur, fx + x_shift + ox, fy + y_shift + oy, line_off,
                        peel_bounds, amp_med, cfg.peel_min_inlier, cfg.peel_max_error_ratio,
                        min_pairs=6, allow_fixed_fallback=False,
                    )
                    if fit and (best_f is None or fit['score'] > best_f['score']):
                        best_f = fit
                if best_f and best_f['inl'] >= 0.92:
                    break
            if best_f is not None:
                _apply_incremental_drop(cur_f, mask, cur_blur, best_f)
                applied += 1
        total_applied += applied
        if applied == 0:
            break
    return total_applied


def _fit_unlock_roi(cur_f, mask, cur_blur, x0_base, y0_base, line_off, tight_bounds, peel_bounds, amp_med, res_p, roi_pk, near_border):
    """Search 5x5 neighborhood for overlapping, stacked, or border-clipped drop unlock."""
    best_f = None
    if roi_pk >= 70.0:
        for oy in (0, -1, 1, -2, 2):
            for ox in (0, -1, 1, -2, 2):
                fit = _fit_incremental_drop(
                    cur_f, mask, cur_blur, x0_base + ox, y0_base + oy, line_off,
                    tight_bounds, amp_med, 0.48, 0.58,
                    min_pairs=8, min_underflow=-2.0, allow_fixed_fallback=(roi_pk >= 105.0),
                    res_p=res_p, min_res_ratio=0.55,
                )
                if fit is not None and fit['score'] < 0.26:
                    fit = None
                if fit is None and roi_pk >= 105.0:
                    fit = _fit_incremental_drop(
                        cur_f, mask, cur_blur, x0_base + ox, y0_base + oy, line_off,
                        tight_bounds, amp_med, 0.38, 0.46,
                        min_pairs=8, min_underflow=0.0, allow_fixed_fallback=True,
                        res_p=res_p, min_res_ratio=0.60,
                    )
                    if fit is not None and fit['score'] < 0.26:
                        fit = None
                if fit and (best_f is None or fit['energy'] > best_f['energy']):
                    best_f = fit
    if best_f is None and near_border:
        for oy in (0, -1, 1, -2, 2):
            for ox in (0, -1, 1, -2, 2):
                fit = _fit_incremental_drop(
                    cur_f, mask, cur_blur, x0_base + ox, y0_base + oy, line_off,
                    peel_bounds, amp_med, 0.68, 0.36,
                    min_pairs=4, min_underflow=-8.0, allow_fixed_fallback=True,
                )
                if fit and (best_f is None or fit['energy'] > best_f['energy']):
                    best_f = fit
    return best_f


def _peel_unlock_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg, orig_res=None):
    """Run one guarded unlock pass for overlapping double-drops, sign edges, and border clips."""
    h, w = cur_f.shape[:2]
    kernel, k_zm, line_off = entry[0], entry[5], entry[7]
    kh, kw = kernel.shape
    pad_y, pad_x, x_shift, y_shift = kh, kw, 1 + max(0, -dx), 1
    peel_bounds = (amp_med - cfg.peel_amplitude_tolerance, amp_med + cfg.peel_amplitude_tolerance)
    tight_bounds = (amp_med - cfg.amplitude_tolerance, amp_med + cfg.amplitude_tolerance)
    res_p = _estimate_drop_residual(cur_f, k=(13 if min(h, w) >= 64 else 11))
    if orig_res is not None:
        res_p = np.minimum(res_p, orig_res)
    if float(res_p.max()) < 24.0:
        return 0
    res_b = cv2.copyMakeBorder(res_p, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
    corr = cv2.matchTemplate(res_b, k_zm, cv2.TM_CCORR)
    cand_y, cand_x = np.where((corr == cv2.dilate(corr, np.ones((3, 3), np.uint8))) & (corr > 6.0))
    if len(cand_y) == 0:
        return 0
    unlocked = 0
    for idx in np.argsort(-corr[cand_y, cand_x])[:36]:
        fy, fx = int(cand_y[idx]) - pad_y, int(cand_x[idx]) - pad_x
        ry0_c, ry1_c, rx0_c, rx1_c = max(0, fy), min(h, fy + kh), max(0, fx), min(w, fx + kw)
        if ry1_c <= ry0_c or rx0_c >= rx1_c:
            continue
        roi_pk = float(res_p[ry0_c:ry1_c, rx0_c:rx1_c].max())
        if roi_pk < 24.0:
            continue
        near_border = fy <= 2 or fy + kh >= h - 2 or fx <= 2 or fx + kw >= w - 2
        best_f = _fit_unlock_roi(
            cur_f, mask, cur_blur, fx + x_shift, fy + y_shift, line_off,
            tight_bounds, peel_bounds, amp_med, res_p, roi_pk, near_border,
        )
        if best_f is not None:
            _apply_incremental_drop(cur_f, mask, cur_blur, best_f)
            unlocked += 1
    return unlocked


def _textured_tv_metrics(patch, dk_m, amp_med):
    """Measure full-patch and two-sided TV reduction (including >=214 clipped pixels)."""
    patch_after = np.clip(patch - amp_med * dk_m[:, :, None], 0.0, 255.0)
    dy_k, dx_k = dk_m[1:, :] - dk_m[:-1, :], dk_m[:, 1:] - dk_m[:, :-1]
    my, mx = np.abs(dy_k) > 0.05, np.abs(dx_k) > 0.05
    dk = np.concatenate([dy_k[my], dx_k[mx]])
    if len(dk) < 8:
        return None
    dim_all = np.concatenate([(patch[1:] - patch[:-1])[my], (patch[:, 1:] - patch[:, :-1])[mx]], axis=0)
    dim_aft = np.concatenate([(patch_after[1:] - patch_after[:-1])[my], (patch_after[:, 1:] - patch_after[:, :-1])[mx]], axis=0)
    tv_all_b, tv_all_a = float(np.abs(dim_all).mean()), float(np.abs(dim_aft).mean())
    rat_all = tv_all_a / max(tv_all_b, 1e-6)
    if tv_all_b < 8.0 or rat_all > 0.64:
        return None
    pos_e, neg_e = dk > 0, dk < 0
    if int(pos_e.sum()) < 3 or int(neg_e.sum()) < 3:
        return None
    rat_pos = float(np.abs(dim_aft[pos_e]).mean()) / max(float(np.abs(dim_all[pos_e]).mean()), 1.0)
    rat_neg = float(np.abs(dim_aft[neg_e]).mean()) / max(float(np.abs(dim_all[neg_e]).mean()), 1.0)
    if max(rat_pos, rat_neg) > 0.84:
        return None
    hi = np.concatenate([
        np.maximum(patch[1:], patch[:-1]).max(axis=2)[my],
        np.maximum(patch[:, 1:], patch[:, :-1]).max(axis=2)[mx],
    ])
    return dk, dim_all, hi, tv_all_b, tv_all_a, rat_all, rat_pos, rat_neg


def _fit_textured_drop(cur_f, mask, cur_blur, x0, y0, line_off, amp_med, res_p):
    """Score adding a drop over high-contrast sign markings or >=214-clipped overlap clusters."""
    h, w = cur_f.shape[:2]
    delta = _incremental_drop_delta(mask, cur_blur, x0, y0, line_off, h, w)
    if delta is None:
        return None
    ry0, ry1, rx0, rx1, py_n, px_n, dk_m = delta
    patch = cur_f[ry0:ry1, rx0:rx1]
    act = dk_m > 0.05
    rest = patch[act] - amp_med * dk_m[act, None]
    if float(rest.min()) < -4.0 or float((rest < 0.0).mean()) > 0.03:
        return None
    core = dk_m >= 0.22
    if int(core.sum()) < 4:
        return None
    res_sub = res_p[ry0:ry1, rx0:rx1]
    exp_core = amp_med * dk_m[core]
    res_core = res_sub[core]
    res_rat = float(res_core.mean() / max(float(exp_core.mean()), 1e-6))
    core_cov = float((res_core >= np.minimum(0.45 * exp_core, 35.0)).mean())
    if res_rat < 0.56 or core_cov < 0.50 or float(res_core.max()) < 65.0:
        return None
    tv = _textured_tv_metrics(patch, dk_m, amp_med)
    if tv is None:
        return None
    dk, dim_all, hi, tv_all_b, tv_all_a, rat_all, rat_pos, rat_neg = tv
    unc = hi < 214.0
    if int(unc.sum()) < 8:
        return None
    dk_u, dim_u = dk[unc], dim_all[unc]
    if float(((dim_u * np.sign(dk_u)[:, None]).min(axis=1) >= 8.0).mean()) < 0.60:
        return None
    a_ch = np.array([_fast_median_1d(dim_u[:, c] / dk_u) for c in range(3)])
    a_med, a_spread = float(np.median(a_ch)), float(a_ch.max() - a_ch.min())
    hi_amp_cap = amp_med + (95.0 if res_rat >= 1.25 else 58.0)
    if not (amp_med - 52.0 <= a_med <= hi_amp_cap) or a_spread > 44.0:
        return None
    clip_m = patch.max(axis=2) >= 214.0
    eff_res_after = np.where(clip_m, np.maximum(res_sub - amp_med * dk_m, 0.0), np.abs(res_sub - amp_med * dk_m))
    res_gain = float(res_sub.sum() - eff_res_after.sum())
    strong_tv = rat_all <= 0.45 and max(rat_pos, rat_neg) <= 0.50 and abs(a_med - amp_med) <= 25.0 and a_spread <= 25.0
    if not strong_tv and (res_gain < 200.0 or core_cov < 0.66):
        return None
    return dict(
        x0=x0, y0=y0, A=amp_med, score=(tv_all_b - tv_all_a) * len(dk) + 0.4 * max(res_gain, 0.0),
        py_new=py_n, px_new=px_n, dk_map=dk_m, roi=(ry0, ry1, rx0, rx1),
    )


def _peel_textured_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg, orig_res):
    """Peel remaining confirmed-template drops sitting over sign edges or 217-clipped clusters."""
    h, w = cur_f.shape[:2]
    kernel, line_off = entry[0], entry[7]
    kh, kw = kernel.shape
    pad_y, pad_x, x_shift, y_shift = kh, kw, 1 + max(0, -dx), 1
    ly, lx = line_off
    k_thr = 0.16 * amp_med * float(kernel.sum())
    total = 0
    for _pass in range(5):
        res_p = np.minimum(_estimate_drop_residual(cur_f), orig_res)
        if float(res_p.max()) < 65.0:
            break
        res_b = cv2.copyMakeBorder(res_p, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
        r_sum = cv2.matchTemplate(res_b, kernel, cv2.TM_CCORR)
        cand_y, cand_x = np.where((r_sum == cv2.dilate(r_sum, np.ones((3, 3), np.uint8))) & (r_sum >= k_thr))
        if len(cand_y) == 0:
            break
        applied, tried = 0, set()
        for idx in np.argsort(-r_sum[cand_y, cand_x])[:10]:
            fy, fx = int(cand_y[idx]) - pad_y, int(cand_x[idx]) - pad_x
            ry0_c, ry1_c, rx0_c, rx1_c = max(0, fy), min(h, fy + kh), max(0, fx), min(w, fx + kw)
            if ry1_c <= ry0_c or rx1_c <= rx0_c or float(res_p[ry0_c:ry1_c, rx0_c:rx1_c].max()) < 65.0:
                continue
            bx, by, best = fx + x_shift, fy + y_shift, None
            for oy in (0, -1, 1, -2, 2):
                for ox in (0, -1, 1, -2, 2):
                    pt = (bx + ox, by + oy)
                    if pt in tried:
                        continue
                    tried.add(pt)
                    py, px = pt[1] + ly, pt[0] + lx
                    inb = (py >= 0) & (py < h) & (px >= 0) & (px < w)
                    if int(inb.sum()) < 3:
                        continue
                    py, px = py[inb], px[inb]
                    nm = mask[py, px] == 0.0
                    if int(nm.sum()) < 2 or float(res_p[py[nm], px[nm]].mean()) < 38.0:
                        continue
                    fit = _fit_textured_drop(cur_f, mask, cur_blur, pt[0], pt[1], line_off, amp_med, res_p)
                    if fit is not None and (best is None or fit['score'] > best['score']):
                        best = fit
            if best is not None:
                _apply_incremental_drop(cur_f, mask, cur_blur, best)
                applied += 1
                total += 1
        if applied == 0:
            break
        total += _peel_standard_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg, orig_res=orig_res)
    return total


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
    img_max = img_f.max(axis=2)
    full_grads = (
        img_f[1:, :, :] - img_f[:-1, :, :], img_f[:, 1:, :] - img_f[:, :-1, :],
        np.maximum(img_max[1:, :], img_max[:-1, :]), np.maximum(img_max[:, 1:], img_max[:, :-1]),
    )
    keys5 = [(dx, 5) for dx in range(-6, 7)]
    best_template = _scan_drop_templates(img_f, res_pad, res_dil, pad_s1, bank, keys5, 0.58, 8, cfg, full_grads)
    if best_template is None:
        keys_alt = [(dx, dy) for dy in (4, 6) for dx in range(-6, 7)]
        best_template = _scan_drop_templates(img_f, res_pad, res_dil, pad_s1, bank, keys_alt, 0.65, 5, cfg, full_grads)
    from_overlap = False
    if best_template is None:
        best_template = _scan_overlapping_drops(img_f, res, bank, keys5, cfg)
        from_overlap = best_template is not None
    if best_template is None:
        return observed.copy()
    _, n_hits, tot_score, best_key, amp_med = best_template
    min_pair = 1.15 if from_overlap else cfg.min_pair_score
    if n_hits < cfg.min_drops or (n_hits == 2 and tot_score < min_pair):
        return observed.copy()
    dx, _ = best_key
    entry = bank[best_key]
    mask = np.zeros((h, w), np.float32)
    cur_blur = np.zeros((h, w), np.float32)
    cur_f = img_f.copy()
    peeled = 0
    for _round in range(6):
        peeled += _peel_standard_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg, orig_res=res)
        unlocked = _peel_unlock_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg, orig_res=res)
        peeled += unlocked
        if unlocked == 0:
            break
    if peeled >= cfg.min_drops:
        peeled += _peel_textured_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg, res)
    if peeled >= cfg.min_drops and int(mask.sum()) >= 10 and cfg.restore_brightness_factor < 1.0:
        cur_f = np.clip((cur_f + 0.5) / cfg.restore_brightness_factor - 0.5, 0.0, 255.0)
    return np.rint(cur_f).astype(np.uint8)


def remove_overlays(observed, *, white_config=None, black_config=None, drop_config=None):
    """Remove white circles, bulk white drops, and black spots at original resolution."""
    without_white = remove_white_circles(observed, config=white_config)
    without_drops = remove_white_drops(without_white, config=drop_config)
    return remove_black_spots(without_drops, config=black_config)


def _luma_rec601(bgr_f):
    """Compute Rec.601 float32 luminance from a float32 BGR array."""
    return 0.114 * bgr_f[:, :, 0] + 0.587 * bgr_f[:, :, 1] + 0.299 * bgr_f[:, :, 2]


def _chroma_safe_luma_scale(bgr_f, y_old, y_new, max_gain=6.0):
    """Scale float32 BGR toward `y_new` while damping dark-quantization chroma/magenta noise."""
    gain = np.clip((y_new + 1.0) / (y_old + 1.0), 0.15, max_gain)
    brighten = gain > 1.0
    delta = bgr_f - y_old[:, :, None]
    chroma_mag = np.max(np.abs(delta), axis=2)
    luma_snr = np.clip((y_old - 6.0) / 20.0, 0.0, 1.0)
    sat_snr = np.clip((chroma_mag - 1.8) / 4.5, 0.0, 1.0)
    w_c = np.maximum(luma_snr, 0.85 * sat_snr)
    mag_excess = np.maximum(0.0, np.minimum(bgr_f[:, :, 0], bgr_f[:, :, 2]) - bgr_f[:, :, 1])
    dark_zone = np.clip((28.0 - y_old) / 16.0, 0.0, 1.0)
    w_c = w_c / (1.0 + 3.0 * dark_zone * (mag_excess / np.maximum(chroma_mag, 1.0)))
    g_chroma = np.where(brighten, 1.0 + (gain - 1.0) * w_c, gain)
    g_chroma = np.minimum(g_chroma, np.where(y_old < 16.0, 1.0 + 3.6 * w_c, max_gain))
    mag_mask = brighten & (y_old < 24.0) & (mag_excess > 0.5)
    if np.any(mag_mask):
        neutral_shift = np.clip(dark_zone * (gain - 1.0) / 4.0, 0.0, 0.65)
        g_chroma = np.where(mag_mask, g_chroma * (1.0 - neutral_shift), g_chroma)
    return np.clip(y_new[:, :, None] + delta * g_chroma[:, :, None], 0.0, 255.0)


def _apply_lab_lightness_preserving_color(img_bgr, lab, new_l, max_gain=4.5):
    """Apply updated LAB lightness `new_l` while preserving hue/saturation on brightening."""
    lab_new = lab.copy()
    lab_new[:, :, 0] = new_l
    out_lab = cv2.cvtColor(lab_new, cv2.COLOR_LAB2BGR)
    brighten = new_l > lab[:, :, 0]
    if not np.any(brighten):
        return out_lab
    bgr_f = img_bgr.astype(np.float32)
    y_old = _luma_rec601(bgr_f)
    y_new = _luma_rec601(out_lab.astype(np.float32))
    out_mul = np.clip(np.rint(_chroma_safe_luma_scale(bgr_f, y_old, y_new, max_gain=max_gain)), 0, 255).astype(np.uint8)
    return np.where(brighten[:, :, None], out_mul, out_lab)


def _highlight_shoulder_protect(bgr_f, y):
    """Return near-white protection weight and pastel-neutralized float32 BGR."""
    min_ch, max_ch = bgr_f.min(axis=2), bgr_f.max(axis=2)
    chroma = max_ch - min_ch
    protect = np.clip((y - 234.0) / 14.0, 0.0, 1.0) * np.clip((18.0 - chroma) / 10.0, 0.0, 1.0)
    pastel = np.clip((y - 242.0) / 8.0, 0.0, 1.0) * np.clip((13.0 - chroma) / 7.0, 0.0, 1.0)
    if np.any(pastel > 0.0):
        target_w = np.where(y > 245.0, np.maximum(y, 252.0), y)
        w = (0.90 * pastel)[:, :, None]
        bgr_f = bgr_f * (1.0 - w) + target_w[:, :, None] * w
    return bgr_f, protect


def _pull_down_white_veil(bgr_f, y, veil_floor_start, veil_target_black, max_veil_gain):
    """Smoothly pull down elevated white haze/veil floors anchored at 255 highlights."""
    m_y = float(y.mean())
    min_ch = bgr_f.min(axis=2)
    p2_min, p5_min = float(np.percentile(min_ch, 2)), float(np.percentile(min_ch, 5))
    eff_floor = p2_min + float(np.clip((m_y - 180.0) / 45.0, 0.0, 1.0)) * (p5_min - p2_min)
    if eff_floor > veil_floor_start and m_y > 90.0:
        strength = float(np.clip((eff_floor - veil_floor_start) / 34.0, 0.0, 1.0)) * float(np.clip((m_y - 90.0) / 35.0, 0.0, 1.0))
        raw_gain = min((255.0 - veil_target_black) / max(255.0 - eff_floor, 16.0), max_veil_gain)
        eff_gain = 1.0 + strength * (raw_gain - 1.0)
        if eff_gain > 1.03:
            bgr_f, protect = _highlight_shoulder_protect(bgr_f, y)
            pix_gain = 1.0 + (eff_gain - 1.0) * (1.0 - protect)
            bgr_f = np.clip(255.0 - (255.0 - bgr_f) * pix_gain[:, :, None], 0.0, 255.0)
            y = _luma_rec601(bgr_f)
    return bgr_f, y


def _lift_dark_exposure(bgr_f, y, m_y, dark_threshold, max_dark_gain, max_extreme_dark_gain):
    """Lift underexposed float32 BGR smoothly with chroma-safe quantization control."""
    lo, hi = float(np.percentile(y, 1)), float(np.percentile(y, 98))
    darkness = float(np.clip((dark_threshold - m_y) / 34.0, 0.0, 1.0))
    eff_max_g = max_dark_gain + (max_extreme_dark_gain - max_dark_gain) * float(np.clip((35.0 - hi) / 20.0, 0.0, 1.0))
    target_lo = min(lo, 6.0)
    target_hi = 172.0 if hi < 60.0 else min(220.0, max(180.0, hi * 1.10))
    gain_lin = 1.0 + darkness * (min((target_hi - target_lo) / max(hi - lo, 8.0), eff_max_g) - 1.0)
    y_st = np.where(y <= lo, y * (target_lo / lo), target_lo + (y - lo) * gain_lin) if (lo > 0.5 and darkness > 0.25) else y * gain_lin
    y_st = np.clip(y_st, 0.0, 255.0)
    m_st = float(y_st.mean())
    target_m = 78.0 + 14.0 * float(np.clip(m_y / 40.0, 0.0, 1.0))
    if 1.0 < m_st < target_m:
        g_est = float(np.log(target_m / 255.0) / np.log(m_st / 255.0))
        gamma = float(np.clip(1.0 - darkness * (1.0 - g_est), 0.68, 1.0))
        span = max(255.0 - target_lo, 1.0)
        norm = np.clip((y_st - target_lo) / span, 0.0, 1.0)
        y_st = np.where(y_st <= target_lo, y_st, target_lo + span * (norm ** gamma))
    return _chroma_safe_luma_scale(bgr_f, y, y_st, max_gain=eff_max_g)


def _darken_bright_exposure(bgr_f, y, m_y, bright_threshold, max_bright_gamma):
    """Deepen overexposed bright crops in lifted-toe float32 space preserving hue."""
    target_m = min(m_y, max(124.0, (bright_threshold - 10.0) + 0.12 * (m_y - bright_threshold)))
    toe = 6.0
    g_est = float(np.log((target_m + toe) / (255.0 + toe)) / np.log(min(m_y + toe, 254.0 + toe) / (255.0 + toe)))
    gamma = float(np.clip(g_est, 1.0, max_bright_gamma))
    if gamma <= 1.03:
        return bgr_f
    bgr_f, protect = _highlight_shoulder_protect(bgr_f, y)
    pix_gamma = 1.0 + (gamma - 1.0) * (1.0 - protect)
    g3 = pix_gamma[:, :, None]
    bgr_rgb_g = np.clip(((bgr_f + toe) / (255.0 + toe)) ** g3 * (255.0 + toe) - toe, 0.0, 255.0)
    y_g = np.clip(((y + toe) / (255.0 + toe)) ** pix_gamma * (255.0 + toe) - toe, 0.0, 255.0)
    bgr_y_g = np.clip(bgr_f * ((y_g + 1.0) / (y + 1.0))[:, :, None], 0.0, 255.0)
    return 0.75 * bgr_rgb_g + 0.25 * bgr_y_g


def standardize_lighting(
    img_bgr,
    *,
    dark_threshold=66.0,
    bright_threshold=140.0,
    veil_floor_start=40.0,
    veil_target_black=20.0,
    max_veil_gain=4.0,
    max_dark_gain=5.0,
    max_extreme_dark_gain=8.0,
    max_bright_gamma=2.5,
):
    """Standardize extreme dark, white-veiled, and overexposed BGR uint8 signs."""
    if not (0.0 <= dark_threshold < bright_threshold <= 255.0):
        raise ValueError("Require 0 <= dark_threshold < bright_threshold <= 255.")
    if not (0.0 <= veil_target_black < 255.0):
        raise ValueError("veil_target_black must be in [0, 255).")
    if max_veil_gain <= 0 or max_dark_gain <= 0 or max_extreme_dark_gain < max_dark_gain or max_bright_gamma < 1.0:
        raise ValueError("Invalid gain or gamma bounds for standardize_lighting.")
    bgr_f = img_bgr.astype(np.float32)
    y = _luma_rec601(bgr_f)
    bgr_f, y = _pull_down_white_veil(bgr_f, y, veil_floor_start, veil_target_black, max_veil_gain)
    m_y = float(y.mean())
    if m_y < dark_threshold:
        bgr_f = _lift_dark_exposure(bgr_f, y, m_y, dark_threshold, max_dark_gain, max_extreme_dark_gain)
    elif m_y > bright_threshold:
        bgr_f = _darken_bright_exposure(bgr_f, y, m_y, bright_threshold, max_bright_gamma)
    return np.clip(np.rint(bgr_f), 0, 255).astype(np.uint8)


def compress_bright_ceiling(img_bgr, *, mean_start=148.0, target_mean_cap=164.0, white_floor=198.0):
    """Smoothly lower glaring post-CLAHE white ceilings while keeping dark sign colors rich."""
    if not (0.0 < mean_start < target_mean_cap < 255.0) or not (120.0 <= white_floor < 255.0):
        raise ValueError("Invalid bounds for compress_bright_ceiling.")
    bgr_f = img_bgr.astype(np.float32)
    y = _luma_rec601(bgr_f)
    m_y = float(y.mean())
    if m_y <= mean_start:
        return img_bgr.copy()
    target_m = mean_start + (target_mean_cap - mean_start) * float(np.tanh((m_y - mean_start) / 36.0))
    w_y = 0.15 + 0.85 * ((y / 255.0) ** 1.35)
    denom = float((y * w_y).mean())
    if denom < 1e-3:
        return img_bgr.copy()
    k = float(np.clip((m_y - target_m) / denom, 0.0, (255.0 - white_floor) / 255.0))
    scale = 1.0 - k * w_y
    return np.clip(np.rint(bgr_f * scale[:, :, None]), 0, 255).astype(np.uint8)


def enhance_dark_sign(
    img_bgr,
    *,
    gamma=0.80,
    clip_limit=1.5,
    max_gain=4.5,
    dark_threshold=50.0,
    tile_grid_size=(4, 4),
):
    """Conditionally enhance severely underexposed BGR uint8 signs without washing out colors.

    Leaves crops with mean LAB lightness >= `dark_threshold` untouched.
    Uses full-precision float32 Rec.601 luma for a strictly monotonic stretch
    and midtone gamma (< 1 lifts shadows) with chroma-safe RGB scaling so dark signs
    stay vivid without 8-bit LAB quantization black holes or magenta speckles.
    """
    if gamma <= 0 or clip_limit < 0 or max_gain <= 0 or dark_threshold < 0:
        raise ValueError("Require gamma > 0, clip_limit >= 0, max_gain > 0, dark_threshold >= 0.")
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    if float(lab[:, :, 0].mean()) >= dark_threshold:
        return img_bgr.copy()

    bgr_f = img_bgr.astype(np.float32)
    y = _luma_rec601(bgr_f)
    lo, hi = float(np.percentile(y, 1)), float(np.percentile(y, 98))
    target_lo = min(lo, 6.0)
    eff_max_gain = max_gain if hi >= 35.0 else max(max_gain, 9.5)
    gain_lin = min((175.0 - target_lo) / max(hi - lo, 8.0), eff_max_gain)
    y_st = np.where(y <= lo, y * (target_lo / lo), target_lo + (y - lo) * gain_lin) if lo > 0.5 else y * gain_lin
    y_st = np.clip(y_st, 0.0, 255.0)
    if gamma != 1.0:
        span = max(255.0 - target_lo, 1.0)
        norm = np.clip((y_st - target_lo) / span, 0.0, 1.0)
        y_st = np.where(y_st <= target_lo, y_st, target_lo + span * (norm ** gamma))
    out = np.clip(np.rint(_chroma_safe_luma_scale(bgr_f, y, y_st, max_gain=eff_max_gain)), 0, 255).astype(np.uint8)
    if clip_limit > 0:
        lab2 = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        new_l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(lab2[:, :, 0])
        out = _apply_lab_lightness_preserving_color(out, lab2, new_l, max_gain=2.2)
    return out


def enhance_bright_sign(
    img_bgr,
    *,
    bright_threshold=185.0,
    floor_threshold=55.0,
    target_black=28.0,
    max_gain=3.5,
    gamma=1.15,
):
    """Conditionally restore contrast and saturation on overexposed / washed-out signs.

    Leaves crops untouched unless mean LAB lightness > `bright_threshold` AND the
    2nd-percentile min-RGB dark floor exceeds `floor_threshold`. Applies a
    highlight-anchored inverse-veil stretch (`255 - (255 - img) * gain`) plus
    mild LAB-L gamma (> 1 deepens midtones while keeping 255 highlights white).
    """
    if max_gain <= 0 or gamma <= 0 or not (0.0 <= target_black < 255.0):
        raise ValueError("Require max_gain > 0, gamma > 0, and 0 <= target_black < 255.")
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    if float(lab[:, :, 0].mean()) <= bright_threshold:
        return img_bgr.copy()
    lo_floor = float(np.percentile(img_bgr.min(axis=2), 2))
    if lo_floor <= floor_threshold:
        return img_bgr.copy()
    gain = min((255.0 - target_black) / max(255.0 - lo_floor, 15.0), max_gain)
    if gain <= 1.05:
        return img_bgr.copy()
    out = np.clip(np.rint(255.0 - (255.0 - img_bgr.astype(np.float32)) * gain), 0, 255).astype(np.uint8)
    if gamma != 1.0:
        lab2 = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab2[:, :, 0] = np.clip(np.rint(255.0 * ((lab2[:, :, 0].astype(np.float32) / 255.0) ** gamma)), 0, 255).astype(np.uint8)
        out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    return out


def _apply_local_gain(light, size):
    """Apply mild local illumination equalization onto the Y-channel luma."""
    min_gain, max_gain, eps_offset = 0.75, 1.50, 10.0
    luma = light.astype(np.float32)
    blur_sigma = max(size / 8.0, 1.0)
    illumination = cv2.GaussianBlur(luma, ksize=(0, 0), sigmaX=blur_sigma)
    gain = np.clip((illumination.mean() + eps_offset) / (illumination + eps_offset), min_gain, max_gain)
    return np.clip(np.rint(luma * gain), 0, 255).astype(np.uint8)


def _apply_post_resize_method(out, size, method):
    """Apply post-resize enhancement or filtering option for `preprocess`."""
    if method == "clahe":
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        return _apply_lab_lightness_preserving_color(out, lab, _clahe().apply(lab[:, :, 0]), max_gain=2.2)
    if method == "white_balance":
        means = out.mean(axis=(0, 1))
        gains = np.clip(means.mean() / np.maximum(means, 1.0), 0.8, 1.2)
        return np.clip(out.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    if method == "median":
        return cv2.medianBlur(out, 3)
    if method == "bilateral":
        return cv2.bilateralFilter(out, d=5, sigmaColor=25, sigmaSpace=2)
    if method in ("exposure_gamma", "local_gain"):
        ycc = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        light = ycc[:, :, 0]
        if method == "exposure_gamma":
            level = float(light.mean())
            gamma = 0.75 if level < 60 else 1.25 if level > 180 else 1.0
            if gamma == 1.0:
                return out
            ycc[:, :, 0] = cv2.LUT(light, _gamma_lut(gamma))
        else:
            ycc[:, :, 0] = _apply_local_gain(light, size)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return out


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
    if (not isinstance(img_bgr, np.ndarray) or img_bgr.dtype != np.uint8
            or img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.size == 0):
        raise ValueError("Expected a nonempty HxWx3 BGR uint8 image.")
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("size must be a positive integer.")
    if method not in ("none", "clahe", "white_balance", "median",
                      "exposure_gamma", "local_gain", "bilateral", "salt_pepper",
                      "median_native", "white_circles", "black_spots", "overlay_cleanup"):
        raise ValueError(f"Unknown preprocessing method: {method!r}")

    native_ops = {
        "salt_pepper": _repair_salt_pepper,
        "median_native": lambda im: cv2.medianBlur(im, 3),
        "white_circles": remove_white_circles,
        "black_spots": remove_black_spots,
        "overlay_cleanup": remove_overlays,
    }
    if method in native_ops:
        img_bgr = native_ops[method](img_bgr)

    height, width = img_bgr.shape[:2]
    if (height, width) == (size, size):
        out = img_bgr.copy()
    else:
        interp = cv2.INTER_AREA if (height >= size and width >= size) else cv2.INTER_LINEAR
        out = cv2.resize(img_bgr, (size, size), interpolation=interp)

    return _apply_post_resize_method(out, size, method)
