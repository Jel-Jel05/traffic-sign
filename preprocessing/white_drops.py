"""Additive 3x3-blurred bulk white rain/salt drop detection and peeling."""

from functools import lru_cache

import cv2
import numpy as np

from .configs import (
    DEFAULT_WHITE_DROP_CONFIG,
    _fast_median_1d,
    _median_ptp_axis,
    _resolve_config,
)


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
