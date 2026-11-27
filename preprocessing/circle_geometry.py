"""Partial-arc circle fitting and concentric glare geometry helpers."""

import cv2
import numpy as np

from .configs import (
    DEFAULT_WHITE_CIRCLE_CONFIG,
    _fast_median_1d,
    _median_ptp_axis,
)


_ANGLES_480 = np.linspace(0, 2 * np.pi, 480, endpoint=False)
_COS_480 = np.cos(_ANGLES_480)
_SIN_480 = np.sin(_ANGLES_480)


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
