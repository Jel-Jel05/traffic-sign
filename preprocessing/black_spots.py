"""Semi-transparent dark/black overlay detection and multiplicative removal."""

import cv2
import numpy as np
from scipy.fft import dctn, idctn

from .configs import (
    DEFAULT_BLACK_SPOT_CONFIG,
    _median_ptp_axis,
    _resolve_config,
)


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
    # OpenCV's native fallback (cv::OcvDctImpl) raises on odd dimensions when
    # Intel IPP is unavailable (e.g. ARM/non-IPP Linux or OpenCV 4.x). Use
    # SciPy's exact orthogonal DCT-II on odd grids so Neumann sum(div)==0 holds
    # with zero padding distortion; even grids keep the fast cv2.dct path.
    odd = bool((h & 1) or (w & 1))
    rhs_dct = dctn(div, type=2, norm="ortho") if odd else cv2.dct(div)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    denom = (2.0 - 2.0 * np.cos(np.pi * yy / h)) + (2.0 - 2.0 * np.cos(np.pi * xx / w))
    denom[0, 0] = 1.0
    phi_dct = rhs_dct / denom
    phi_dct[0, 0] = 0.0
    return idctn(phi_dct, type=2, norm="ortho") if odd else cv2.idct(phi_dct)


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
