"""Translucent white circle and glare overlay detection and removal."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from .circle_geometry import _detect_white_layers
from .configs import (
    DEFAULT_WHITE_CIRCLE_CONFIG,
    _fast_median_1d,
    _median_ptp_axis,
    _resolve_config,
)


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
