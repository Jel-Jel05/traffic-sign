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
    usable = denom.min(axis=1) > 8.0
    n_usable = int(usable.sum())
    if n_usable < 10:
        return None
    pin, pout, denom = pin[usable], pout[usable], denom[usable]
    diff = pin - pout
    ratio = diff / denom
    a, spread = _median_ptp_axis(ratio, axis=1)
    consistent = (a >= 12.0 / 255.0) & (a < cfg.max_white_opacity) & (spread < cfg.max_channel_spread) & (diff.min(axis=1) >= 1.0)
    if int(consistent.sum()) < 8:
        return None
    bin_top = max(0.901, cfg.max_white_opacity + 0.051)
    hist, bins = np.histogram(a[consistent], bins=np.arange(0, bin_top, 0.02))
    idx = int(np.argmax(hist))
    cluster = consistent & (np.abs(a - 0.5 * (bins[idx] + bins[idx + 1])) < 0.035)
    support = int(cluster.sum())
    fraction = support / len(a)
    min_f = cfg.min_boundary_fraction if min_fraction is None else min_fraction
    if support < 10 or fraction < min_f:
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
            if (item['cx'], item['cy']) != (scx, scy) and np.hypot(item['cx'] - scx, item['cy'] - scy) <= 4.5:
                for dr in range(-3, 4):
                    r_try = item['radius'] + dr
                    if r_try < 3:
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
    min_harm_frac = 0.26 if washed_out else 0.35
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
        elif radii[0] >= 7 and group[0]['fraction'] >= 0.35:
            r0 = radii[0]
            probe_radii = [r0 // 2, 2 * r0, 3 * r0, 4 * r0]
        else:
            continue
        existing_r = set(radii)
        for r_try in probe_radii:
            if r_try < 5 or r_try > max_rad or any(abs(r_try - er) <= 2 for er in existing_r):
                continue
            res = _eval_cv_circle(obs_f, cx, cy, r_try, cfg, min_fraction=min_harm_frac)
            if res is not None and res[4] >= 15 and res[5] <= max_overshoot:
                harmonic_add.append(_circle_result_dict(res, cx, cy, r_try))
                existing_r.add(r_try)
    refined.extend(harmonic_add)


def _refine_white_layers(observed, layers, scale, cfg, washed_out):
    """Snap coarse circle candidates onto exact native-res cv2.circle boundaries."""
    obs_f = observed.astype(np.float32)
    height, width = obs_f.shape[:2]
    max_rad = round(max(height, width) * 1.7)
    min_f = min(cfg.min_boundary_fraction, 0.16)
    max_overshoot = 0.22 if washed_out else 0.14
    span = 3 if washed_out else 2
    refined = [b for b in (_snap_circle_to_grid(obs_f, row, scale, span, cfg, min_f, max_overshoot) for row in layers) if b]
    _align_concentric_centers(obs_f, refined, cfg, min_f, max_overshoot)
    _complete_harmonic_rings(obs_f, refined, cfg, washed_out, max_overshoot, max_rad)

    center_counts = Counter((item['cx'], item['cy']) for item in refined)
    clean_refined = [
        item for item in refined
        if not (center_counts[(item['cx'], item['cy'])] == 1 and item['fraction'] < 0.85
                and float(item['alpha_bgr'].min() / max(float(item['alpha_bgr'].max()), 1e-6)) < 0.62)
    ]
    dedup = []
    for item in sorted(clean_refined, key=lambda d: (d['fraction'] - d['overshoot'], d['support']), reverse=True):
        if not any(np.hypot(item['cx'] - p['cx'], item['cy'] - p['cy']) <= 2 and abs(item['radius'] - p['radius']) <= 1 for p in dedup):
            dedup.append(item)
    return dedup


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


def _build_white_transmission(observed, layers, scale, cfg, washed_out):
    """Build per-pixel transmission `T`, confidence map, and layer union mask."""
    height, width = observed.shape[:2]
    T = np.ones((height, width, 3), np.float32)
    confidence = np.zeros((height, width), np.float32)
    union = np.zeros((height, width), bool)
    if cfg.refine_exact_circle:
        refined = _refine_white_layers(observed, layers, scale, cfg, washed_out)
        if not refined:
            return None
        if not washed_out and cfg.require_concentric_pair and len(refined) < 2:
            if not any(i['fraction'] >= 0.72 and i['overshoot'] <= 0.06 and i['support'] >= 40 for i in refined):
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
    if not layers:
        return observed.copy()
    built = _build_white_transmission(observed, layers, scale, cfg, washed_out)
    if built is None:
        return observed.copy()
    T, confidence, union = built
    out_f = _invert_white_layers(observed, T, confidence, cfg)
    if cfg.remove_small_flares:
        out_f = _remove_small_white_flares(out_f, cfg)
    out_f = _apply_global_white_veil(out_f, union, cfg)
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
            if not config.min_spot_area_fraction <= area / gray.size <= 0.70 or min(box_width, box_height) < min(height, width) * 0.10:
                continue
            region = labels == label
            contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contour = max(contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, max(0.7, perimeter * 0.012), True)[:, 0, :]
            following = np.roll(polygon, -1, axis=0)
            lengths = np.linalg.norm(following - polygon, axis=1)
            border = (
                ((polygon[:, 0] == 0) & (following[:, 0] == 0)) | ((polygon[:, 0] == width - 1) & (following[:, 0] == width - 1))
                | ((polygon[:, 1] == 0) & (following[:, 1] == 0)) | ((polygon[:, 1] == height - 1) & (following[:, 1] == height - 1))
            )
            long_edges = (lengths >= max(3, min(height, width) * 0.18)) & ~border
            thickness = cv2.distanceTransform(np.pad(region.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1].max() * 2
            if long_edges.sum() < 2 or lengths[long_edges].sum() / max(1, perimeter) < 0.24 or thickness < max(2.5, min(height, width) * 0.06) or np.std(gray[region]) > 5:
                continue
            filled = np.zeros((height, width), np.uint8)
            cv2.drawContours(filled, [contour], -1, 1, -1)
            regions.append((filled.astype(bool), 'flat polygon'))
    return regions


def _connected_dark_regions(observed, config=DEFAULT_BLACK_SPOT_CONFIG):
    """Find irregular dark shapes at several brightness levels."""
    gray = cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    thresholds = np.unique(np.r_[np.arange(12, 181, 12), np.percentile(gray, np.arange(5, 66, 5)).astype(int)])
    regions, seen = [], set()
    for threshold in thresholds:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((gray <= threshold).astype(np.uint8), connectivity=8)
        for label in sorted(range(1, count), key=lambda lbl: -stats[lbl, cv2.CC_STAT_AREA])[:8]:
            _, _, box_width, box_height, area = stats[label]
            if not (config.min_spot_area_fraction <= area / gray.size <= 0.55 and min(box_width, box_height) >= min(height, width) * 0.08):
                continue
            region = labels == label
            if cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5).max() * 2 < max(2.5, min(height, width) * 0.06):
                continue
            fingerprint = np.packbits(region).tobytes()
            if fingerprint not in seen:
                seen.add(fingerprint)
                regions.append((region, 'connected dark shape'))
    return regions


def _extract_hough_segments(edges, side):
    """Extract deduplicated straight edge normals for triangle polygon proposals."""
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=max(6, round(side * 0.10)),
        minLineLength=max(5, round(side * 0.15)), maxLineGap=max(1, round(side * 0.025)),
    )
    segments = []
    if lines is None:
        return segments
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a, b = float(y2 - y1), float(x1 - x2)
        length = np.hypot(a, b)
        if not length:
            continue
        normal, offset = np.array([a, b]) / length, -(a * x1 + b * y1) / length
        if normal[0] < 0:
            normal, offset = -normal, -offset
        if not any(abs(np.dot(normal, p[0])) > 0.997 and abs(offset - p[1]) < 2 for p in segments):
            segments.append((normal, offset, float(length)))
    return sorted(segments, key=lambda row: -row[2])[:24]


def _triangle_dark_candidates(width, height, edges, segments, config):
    """Build valid triangle overlay candidates from triples of Canny Hough segments."""
    side = min(height, width)
    regions, seen = [], set()
    edge_support = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
    for triple in combinations(segments, 3):
        points = []
        for left, right in ((0, 1), (1, 2), (2, 0)):
            design = np.array([triple[left][0], triple[right][0]])
            if abs(np.linalg.det(design)) < 0.17:
                break
            point = np.linalg.solve(design, -np.array([triple[left][1], triple[right][1]]))
            if not (-0.3 * width <= point[0] <= 1.3 * width and -0.3 * height <= point[1] <= 1.3 * height):
                break
            points.append(point)
        if len(points) != 3:
            continue
        pts_arr = np.asarray(points)
        if np.min(np.linalg.norm(pts_arr - np.roll(pts_arr, 1, axis=0), axis=1)) < side * 0.12:
            continue
        polygon = np.rint(pts_arr).astype(np.int32)
        mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(mask, polygon, 1)
        boundary = np.zeros((height, width), np.uint8)
        cv2.polylines(boundary, [polygon], True, 1, 1)
        if not boundary.sum() or np.mean(edge_support[boundary > 0]) < 0.60:
            continue
        fingerprint = np.packbits(mask).tobytes()
        if max(6, height * width * config.min_spot_area_fraction) <= int(mask.sum()) <= height * width * 0.65 and fingerprint not in seen:
            seen.add(fingerprint)
            regions.append((mask.astype(bool), 'three straight boundaries'))
    return regions


def _dark_region_candidates(observed, config=DEFAULT_BLACK_SPOT_CONFIG):
    """Propose flat, connected, and straight-edged dark regions."""
    height, width = observed.shape[:2]
    edges = cv2.Canny(cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY), 24, 65)
    segments = _extract_hough_segments(edges, min(height, width))
    return (
        _flat_dark_regions(observed, config=config)
        + _connected_dark_regions(observed, config=config)
        + _triangle_dark_candidates(width, height, edges, segments, config)
    )


def _dark_boundary_pairs(observed, mask):
    """Collect neighboring colors from both sides of a proposed dark region."""
    obs_f = observed if observed.dtype == np.float32 else observed.astype(np.float32)
    h, w = mask.shape
    inside, outside = [], []
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        for offset in (1, 2):
            sy, sx = dy * offset, dx * offset
            y_in0, y_in1 = max(0, sy), h + min(0, sy)
            x_in0, x_in1 = max(0, sx), w + min(0, sx)
            valid = mask[y_in0:y_in1, x_in0:x_in1] & ~mask[y_in0 - sy:y_in1 - sy, x_in0 - sx:x_in1 - sx]
            if valid.any():
                inside.append(obs_f[y_in0:y_in1, x_in0:x_in1][valid])
                outside.append(obs_f[y_in0 - sy:y_in1 - sy, x_in0 - sx:x_in1 - sx][valid])
    if not inside:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    return np.concatenate(inside), np.concatenate(outside)


def _dark_brightness_scale(observed):
    """Scale factor in [0.15, 1.0]: 1.0 on normal crops, lower on very dark crops."""
    p95 = float(np.percentile(observed.max(axis=2), 95))
    return float(np.clip(p95 / 120.0, 0.15, 1.0))


def _best_dark_transmission_guess(outer_colors, observed_colors, colored, color_t, config, s):
    """Grid-search transmission `T` and neutral offset across darker boundary pixels."""
    guesses = list(np.arange(0.10, 0.86, 0.05))
    if config.min_transmission < 0.07:
        guesses = [config.min_transmission] + guesses
    if colored.any():
        histogram, bins = np.histogram(color_t[colored], bins=np.arange(0.05, 0.91, 0.025))
        guesses.extend((bins[i] + bins[i + 1]) / 2 for i in np.argsort(histogram)[-3:] if histogram[i])
    neutral_tol, mode_tol = max(2.0, 8.0 * s), max(1.5, 5.0 * s)
    max_off, bin_step = max(10.0, 55.0 * s), max(1.0, 3.0 * s)
    hist_bins = np.arange(-4.0 * s, max_off + bin_step + 1.0, bin_step)
    best = None
    for T in guesses:
        offsets = observed_colors - T * outer_colors
        offset_values, spread = _median_ptp_axis(offsets, axis=1)
        valid = (spread < neutral_tol) & (offset_values >= -3.0 * s) & (offset_values <= max_off)
        if int(valid.sum()) < 8:
            continue
        histogram, bins = np.histogram(offset_values[valid], bins=hist_bins)
        idx = int(np.argmax(histogram))
        mode = (bins[idx] + bins[idx + 1]) / 2
        good = valid & (np.abs(offset_values - mode) < mode_tol) & (np.max(np.abs(offsets - mode), axis=1) < neutral_tol)
        support = int(good.sum())
        if best is None or support > best[0]:
            best = (support, T, mode, good)
    return best, max_off


def _refine_dark_fit_ols(outer_colors, observed_colors, good, fit_tol):
    """Run two-step OLS refinement of `(T, offset)` on inlier boundary pixels."""
    T, offset = 1.0, 0.0
    for _ in range(2):
        g_cnt = int(good.sum())
        if g_cnt < 4:
            return None
        design = np.column_stack((outer_colors[good].ravel(), np.ones(g_cnt * 3)))
        T, offset = np.linalg.lstsq(design, observed_colors[good].ravel(), rcond=None)[0]
        good = np.max(np.abs(observed_colors - (T * outer_colors + offset)), axis=1) < fit_tol
    return T, offset, good


def _fit_dark_layer(observed, mask, config=DEFAULT_BLACK_SPOT_CONFIG, *, dark_scale=None):
    """Fit observed = T * original + offset, where offset = alpha * overlay_color."""
    inner, outer = _dark_boundary_pairs(observed, mask)
    n_inner = len(inner)
    if n_inner < 12:
        return None
    s = (_dark_brightness_scale(observed) if config.scale_for_dark_images else 1.0) if dark_scale is None else dark_scale
    darker_inside = np.mean(outer - inner, axis=1) > max(2.5, 10.0 * s)
    if float(darker_inside.mean()) < config.min_darker_ratio:
        return None
    outer_colors, observed_colors = outer[darker_inside], inner[darker_inside]
    c_out = outer_colors - outer_colors.mean(axis=1, keepdims=True)
    c_in = observed_colors - observed_colors.mean(axis=1, keepdims=True)
    energy = np.sum(c_out * c_out, axis=1)
    color_t = np.sum(c_out * c_in, axis=1) / np.maximum(energy, 1)
    colored = energy > max(14.0, 150.0 * s * s)
    best, max_off = _best_dark_transmission_guess(outer_colors, observed_colors, colored, color_t, config, s)
    if best is None:
        return None
    support, _, _, good = best
    min_std = max(2.0, (7.0 if support / n_inner >= 0.65 else 10.5) * s)
    if support < 10 or support / n_inner < config.min_fit_support_fraction or float(np.std(outer_colors[good])) < min_std:
        return None
    ols = _refine_dark_fit_ols(outer_colors, observed_colors, good, max(2.0, 7.0 * s))
    if ols is None:
        return None
    T, offset, good = ols
    if not (config.min_transmission <= T <= 0.86 and -2.0 * s <= offset <= max_off
            and offset / max(0.01, 1 - T) <= max(16.0, 70.0 * s)):
        return None
    g_cnt = int(good.sum())
    fraction = g_cnt / n_inner
    if fraction < config.min_boundary_fraction:
        return None
    min_col_ratio = config.min_colored_boundary_ratio * (max(0.45, s) if s < 0.5 else 1.0)
    if int(np.count_nonzero(good & colored)) < max(config.min_colored_boundary_pairs, g_cnt * min_col_ratio):
        return None
    offset, T = max(0.0, float(offset)), float(T)
    restored = (observed[mask].astype(float) - offset) / T
    if float(np.mean(np.any((restored < -12) | (restored > 267), axis=1))) > 0.12:
        return None
    residual = _fast_median_1d(np.abs(observed_colors[good] - (T * outer_colors[good] + offset)))
    confidence = float(np.clip((fraction - 0.15) / 0.50, 0, 1) * np.clip(1 - residual / max(3.5, 12.0 * s), 0.2, 1))
    confidence *= float(np.clip(T / 0.12, 0.35, 1))
    return dict(T=T, alpha=1 - T, offset=offset, confidence=confidence)


def _fill_enclosed_holes(mask, gray, s):
    """Fill small 4-connected internal dark holes without leaking outward or brightening un-occluded gaps."""
    if not mask.any():
        return mask
    max_hole = max(16, round(int(mask.sum()) * 0.12))
    dark_limit = float(gray[mask].max()) + max(2.5, 5.0 * s)
    n_c, lbl, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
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
            out |= fill_px & (cv2.dilate(out.astype(np.uint8), adj_kernel) > 0)
    return out


def _exterior_color_palette(observed_f, gray, seed, proposal, bin_w, n_bins, s):
    """Build quantized exterior RGB color palette from pixels outside `proposal`."""
    pixels = observed_f[~proposal]
    if len(pixels) < 10:
        return None
    bins = (pixels // bin_w).astype(int)
    keys = bins[:, 0] * (n_bins * n_bins) + bins[:, 1] * n_bins + bins[:, 2]
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    palette = np.array(
        [pixels[inv == idx].mean(axis=0) for idx in np.argsort(counts)[-24:] if counts[idx] >= max(2, len(pixels) * 0.003)],
        dtype=np.float32,
    ).reshape(-1, 3)
    neutral_material = (np.ptp(observed_f, axis=2) < max(6.0, 20.0 * s)) & (gray > np.percentile(gray[seed], 90) + max(2.5, 10.0 * s))
    bright = observed_f[(~seed) & ((gray >= np.percentile(gray, 85)) | neutral_material)]
    if len(bright):
        b_bins = (bright // bin_w).astype(int)
        b_keys = b_bins[:, 0] * (n_bins * n_bins) + b_bins[:, 1] * n_bins + b_bins[:, 2]
        _, b_inv, b_counts = np.unique(b_keys, return_inverse=True, return_counts=True)
        extra = [bright[b_inv == idx].mean(axis=0) for idx in np.argsort(b_counts)[-12:] if b_counts[idx] >= 3]
        if extra:
            palette = np.vstack((palette, extra))
    return palette if len(palette) >= 2 else None


def _compatible_dark_mask(proposal, seed, observed_f, gray, fit, ext_err, ext_margin, min_comp, s):
    """Filter `proposal` to 4-connected dark pixels matching darkened exterior colors."""
    bin_w = max(2, round(8 * s))
    n_bins = 256 // bin_w + 1
    palette = _exterior_color_palette(observed_f, gray, seed, proposal, bin_w, n_bins, s)
    if palette is None:
        return None
    transformed = fit['T'] * palette + fit['offset']
    inside_colors = observed_f[proposal]
    normal_error = np.min(np.max(np.abs(inside_colors[:, None] - palette), axis=2), axis=1)
    dark_error = np.min(np.max(np.abs(inside_colors[:, None] - transformed), axis=2), axis=1)
    neutral_continuation = (
        (np.ptp(inside_colors, axis=1) < max(4.0, 15.0 * s))
        & (inside_colors.mean(axis=1) > fit['offset'] + max(2.0, 8.0 * s))
        & (dark_error < max(1.5, 6.0 * s))
    )
    refined = np.zeros(seed.shape, bool)
    refined[proposal] = (dark_error < ext_err) & ((dark_error + ext_margin < normal_error) | neutral_continuation)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(refined.astype(np.uint8), connectivity=4)
    keep = [lbl for lbl in np.unique(labels[seed]) if lbl > 0 and stats[lbl, cv2.CC_STAT_AREA] >= min_comp]
    refined = np.isin(labels, keep) if keep else np.zeros(seed.shape, bool)
    return _fill_enclosed_holes(refined, gray, s) if refined.any() else refined


def _extend_dark_region(observed, seed, fit, proposals, config=DEFAULT_BLACK_SPOT_CONFIG, *, dark_scale=None):
    """Follow the same dark layer across colored and white sign material."""
    s = (_dark_brightness_scale(observed) if config.scale_for_dark_images else 1.0) if dark_scale is None else dark_scale
    observed_f = observed.astype(np.float32)
    gray = observed_f.mean(axis=2)
    best = (seed, fit)
    radius = max(2, round(min(seed.shape) * 0.10))
    search = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)).astype(bool)
    matches = []
    for proposal in [mask for mask, _ in proposals] + [search]:
        intersection = int((proposal & seed).sum())
        if seed.sum() * 0.75 <= intersection and seed.sum() * 1.1 <= proposal.sum() <= seed.sum() * 12:
            matches.append((intersection / max(1, proposal.sum()), proposal))
    proposals_to_check = [seed] + [p for _, p in sorted(matches, key=lambda row: -row[0])[:8]]
    ext_err, ext_margin = max(1.5, config.mask_extension_error * s), max(0.75, config.mask_extension_margin * s)
    min_comp = max(6, round(seed.size * 0.002))
    for proposal in proposals_to_check:
        refined = _compatible_dark_mask(proposal, seed, observed_f, gray, fit, ext_err, ext_margin, min_comp, s)
        if refined is None or not refined.any():
            continue
        if proposal is seed:
            seed_refit = _fit_dark_layer(observed_f, refined, config=config, dark_scale=s)
            best = (refined, seed_refit if (seed_refit and seed_refit['confidence'] >= fit['confidence'] * 0.85) else fit)
            continue
        candidate_fit = _fit_dark_layer(observed_f, refined, config=config, dark_scale=s)
        if (
            candidate_fit
            and refined.sum() > best[0].sum() * 1.05
            and candidate_fit['confidence'] >= best[1]['confidence'] * 0.88
            and not (best[1]['confidence'] >= config.min_border_confidence and candidate_fit['confidence'] < config.min_border_confidence)
        ):
            best = (refined, candidate_fit)
    return best


def _merge_dark_layers(sample, candidates, cfg, dark_scale):
    """Merge candidate regions sharing transmission `T` and neutral offset into layers."""
    layers = []
    sample_f = sample.astype(np.float32)
    for region, kind in candidates:
        fit = _fit_dark_layer(sample_f, region, config=cfg, dark_scale=dark_scale)
        if fit is None or 1 / fit['T'] > cfg.max_brightening_gain + 1e-6:
            continue
        strong_poly = kind != 'connected dark shape' and fit['confidence'] >= cfg.min_interior_confidence * 0.65
        layer = next((l for l in layers if abs(l['fit']['T'] - fit['T']) < 0.035 and abs(l['fit']['offset'] - fit['offset']) < 3), None)
        if layer is None:
            layers.append(dict(region=region.copy(), fit=fit, kind=kind, has_polygon=strong_poly))
        else:
            layer['region'] |= region
            layer['has_polygon'] = layer['has_polygon'] or strong_poly
            if fit['confidence'] > layer['fit']['confidence']:
                layer['fit'], layer['kind'] = fit, kind
    return layers


def _restore_dark_layers(observed, sample, layers, candidates, cfg, dark_scale):
    """Extend merged dark layers, upsample maps, and invert validated dark attenuation."""
    height, width = observed.shape[:2]
    sample_f = sample.astype(np.float32)
    strength = np.zeros(sample.shape[:2], np.float32)
    T = np.ones(sample.shape[:2], np.float32)
    offset = np.zeros(sample.shape[:2], np.float32)
    for layer in layers:
        region, fit = layer['region'], layer['fit']
        combined_fit = _fit_dark_layer(sample_f, region, config=cfg, dark_scale=dark_scale)
        if combined_fit and combined_fit['confidence'] > fit['confidence']:
            fit = combined_fit
        region, fit = _extend_dark_region(sample, region, fit, candidates, config=cfg, dark_scale=dark_scale)
        if dark_scale < 0.6 and region.mean() < 0.025:
            continue
        touches_border = region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any()
        min_conf = cfg.min_border_confidence if (not layer['has_polygon']) and touches_border else cfg.min_interior_confidence
        if fit['confidence'] < min_conf or 1 / fit['T'] > cfg.max_brightening_gain + 1e-6:
            continue
        accepted = region & (fit['confidence'] > strength)
        strength[accepted], T[accepted], offset[accepted] = fit['confidence'], fit['T'], fit['offset']
    strength = np.minimum(cv2.resize(strength, (width, height), interpolation=cv2.INTER_NEAREST) / cfg.full_removal_confidence, 1.0)
    T = cv2.resize(T, (width, height), interpolation=cv2.INTER_NEAREST)
    offset = cv2.resize(offset, (width, height), interpolation=cv2.INTER_NEAREST)
    out = observed.copy()
    obs_f = observed.astype(np.float32)
    restored = (obs_f - offset[..., None]) / T[..., None]
    possible = np.all((restored >= cfg.restored_min_pixel) & (restored <= cfg.restored_max_pixel), axis=2)
    mask = (strength > 0) & possible
    out[mask] = np.clip(np.rint(obs_f[mask] * (1 - strength[mask, None]) + np.clip(restored, 0, 255)[mask] * strength[mask, None]), 0, 255).astype(np.uint8)
    return out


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
    layers = _merge_dark_layers(sample, candidates, cfg, dark_scale)
    return _restore_dark_layers(observed, sample, layers, candidates, cfg, dark_scale)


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
        k = 9 if min(h, w) >= 32 else 7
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


def _peel_standard_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg):
    """Iteratively peel standard isolated or newly exposed logical-OR white drops."""
    h, w = cur_f.shape[:2]
    kernel, k_zm, line_off = entry[0], entry[5], entry[7]
    kh, kw = kernel.shape
    pad_y, pad_x, x_shift, y_shift = kh, kw, 1 + max(0, -dx), 1
    peel_bounds = (amp_med - cfg.peel_amplitude_tolerance, amp_med + cfg.peel_amplitude_tolerance)
    for _pass in range(cfg.max_passes + 2):
        res_p = _estimate_drop_residual(cur_f)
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
        if applied == 0:
            break


def _peel_unlock_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg):
    """Run one guarded unlock pass for overlapping double-drops, sign edges, and border clips."""
    h, w = cur_f.shape[:2]
    kernel, k_zm, line_off = entry[0], entry[5], entry[7]
    kh, kw = kernel.shape
    pad_y, pad_x, x_shift, y_shift = kh, kw, 1 + max(0, -dx), 1
    peel_bounds = (amp_med - cfg.peel_amplitude_tolerance, amp_med + cfg.peel_amplitude_tolerance)
    tight_bounds = (amp_med - cfg.amplitude_tolerance, amp_med + cfg.amplitude_tolerance)
    res_p = _estimate_drop_residual(cur_f, k=(13 if min(h, w) >= 64 else None))
    if float(res_p.max()) < 24.0:
        return 0
    res_b = cv2.copyMakeBorder(res_p, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
    corr = cv2.matchTemplate(res_b, k_zm, cv2.TM_CCORR)
    cand_y, cand_x = np.where((corr == cv2.dilate(corr, np.ones((3, 3), np.uint8))) & (corr > 6.0))
    if len(cand_y) == 0:
        return 0
    unlocked = 0
    for idx in np.argsort(-corr[cand_y, cand_x]):
        fy, fx = int(cand_y[idx]) - pad_y, int(cand_x[idx]) - pad_x
        ry0_c, ry1_c, rx0_c, rx1_c = max(0, fy), min(h, fy + kh), max(0, fx), min(w, fx + kw)
        if ry1_c <= ry0_c or rx0_c >= rx1_c:
            continue
        roi_pk = float(res_p[ry0_c:ry1_c, rx0_c:rx1_c].max())
        if roi_pk < 24.0:
            continue
        x0_base, y0_base = fx + x_shift, fy + y_shift
        best_f = None
        if roi_pk >= 70.0:
            for oy in (0, -1, 1, -2, 2):
                for ox in (0, -1, 1, -2, 2):
                    fit = _fit_incremental_drop(
                        cur_f, mask, cur_blur, x0_base + ox, y0_base + oy, line_off,
                        tight_bounds, amp_med, 0.48, 0.62,
                        min_pairs=8, min_underflow=-2.0, allow_fixed_fallback=(roi_pk >= 105.0),
                        res_p=res_p, min_res_ratio=0.55,
                    )
                    if fit and (best_f is None or fit['energy'] > best_f['energy']):
                        best_f = fit
        if best_f is None and (fy <= 2 or fy + kh >= h - 2 or fx <= 2 or fx + kw >= w - 2):
            for oy in (0, -1, 1, -2, 2):
                for ox in (0, -1, 1, -2, 2):
                    fit = _fit_incremental_drop(
                        cur_f, mask, cur_blur, x0_base + ox, y0_base + oy, line_off,
                        peel_bounds, amp_med, 0.68, 0.36,
                        min_pairs=4, min_underflow=-8.0, allow_fixed_fallback=True,
                    )
                    if fit and (best_f is None or fit['energy'] > best_f['energy']):
                        best_f = fit
        if best_f is not None:
            _apply_incremental_drop(cur_f, mask, cur_blur, best_f)
            unlocked += 1
    return unlocked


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
    best_template = _scan_drop_templates(img_f, res_pad, res_dil, pad_s1, bank, [(dx, 5) for dx in range(-6, 7)], 0.58, 8, cfg, full_grads)
    if best_template is None:
        keys_alt = [(dx, dy) for dy in (4, 6) for dx in range(-6, 7)]
        best_template = _scan_drop_templates(img_f, res_pad, res_dil, pad_s1, bank, keys_alt, 0.65, 5, cfg, full_grads)
    if best_template is None:
        return observed.copy()
    _, n_hits, tot_score, best_key, amp_med = best_template
    if n_hits < cfg.min_drops or (n_hits == 2 and tot_score < cfg.min_pair_score):
        return observed.copy()
    dx, _ = best_key
    entry = bank[best_key]
    mask = np.zeros((h, w), np.float32)
    cur_blur = np.zeros((h, w), np.float32)
    cur_f = img_f.copy()
    for _round in range(5):
        _peel_standard_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg)
        if _peel_unlock_drops(cur_f, mask, cur_blur, entry, dx, amp_med, cfg) == 0:
            break
    return np.rint(cur_f).astype(np.uint8)


def remove_overlays(observed, *, white_config=None, black_config=None, drop_config=None):
    """Remove white circles, black spots, and bulk white drops at original resolution."""
    cleaned = remove_black_spots(
        remove_white_circles(observed, config=white_config),
        config=black_config,
    )
    return remove_white_drops(cleaned, config=drop_config)


def _apply_lab_lightness_preserving_color(img_bgr, lab, new_l, max_gain=4.5):
    """Apply updated LAB lightness `new_l` while preserving hue/saturation on brightening."""
    lab_new = lab.copy()
    lab_new[:, :, 0] = new_l
    out_lab = cv2.cvtColor(lab_new, cv2.COLOR_LAB2BGR)
    brighten = new_l > lab[:, :, 0]
    if not np.any(brighten):
        return out_lab
    gray_old = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_new = cv2.cvtColor(out_lab, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gain = np.clip((gray_new + 2.0) / (gray_old + 2.0), 1.0, max_gain)
    out_mul = np.clip(np.rint(img_bgr.astype(np.float32) * gain[:, :, None]), 0, 255).astype(np.uint8)
    return np.where(brighten[:, :, None], out_mul, out_lab)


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
    and midtone gamma (< 1 lifts shadows) with scalar RGB gain so dark signs
    stay vivid without 8-bit LAB quantization black holes.
    """
    if gamma <= 0 or clip_limit < 0 or max_gain <= 0 or dark_threshold < 0:
        raise ValueError("Require gamma > 0, clip_limit >= 0, max_gain > 0, dark_threshold >= 0.")
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    if float(lab[:, :, 0].mean()) >= dark_threshold:
        return img_bgr.copy()

    bgr_f = img_bgr.astype(np.float32)
    y = 0.114 * bgr_f[:, :, 0] + 0.587 * bgr_f[:, :, 1] + 0.299 * bgr_f[:, :, 2]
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
    pix_gain = np.clip((y_st + 1.5) / (y + 1.5), 1.0, eff_max_gain)
    out = np.clip(np.rint(bgr_f * pix_gain[:, :, None]), 0, 255).astype(np.uint8)
    if clip_limit > 0:
        lab2 = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        new_l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(lab2[:, :, 0])
        out = _apply_lab_lightness_preserving_color(out, lab2, new_l, max_gain=3.0)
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
        return _apply_lab_lightness_preserving_color(out, lab, _clahe().apply(lab[:, :, 0]), max_gain=3.0)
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
