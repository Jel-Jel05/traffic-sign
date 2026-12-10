"""Strictly gated native-resolution restoration for harsh acquisition artifacts.

Each restorer checks a calibrated image-level gate first so clean signs pass
through bit-identically (~98-100% untouched on clean GTSRB test images):
  1) `remove_impulse_noise` : selective salt-and-pepper impulse median repair
     (bilateral filtering leaves 0/255 impulses untouched).
  2) `remove_rain_streaks`  : thin neutral-white linear rain-streak inpainting
     (targets 1-2px elongated bright lines while leaving wide white arrows/rings intact).
  3) `remove_channel_cast`  : single-channel additive black-level floor & peak-gain
     correction (cancels R/G/B channel floods without gray-world washing out red/blue signs).
"""

import cv2
import numpy as np


def remove_impulse_noise(
    img_bgr,
    *,
    density_thresh=0.020,
    polarity_min=0.004,
    single_polarity_thresh=0.035,
    extreme_margin=10,
    diff_thresh=55,
    return_triggered=False,
):
    """Replace ONLY isolated extreme salt/pepper spikes when image-level density triggers."""
    med3 = cv2.medianBlur(img_bgr, 3)
    diff = np.abs(img_bgr.astype(np.int16) - med3.astype(np.int16))
    hi = 255 - int(extreme_margin)
    lo = int(extreme_margin)
    salt_ch = (img_bgr >= hi) & (diff >= diff_thresh)
    pepp_ch = (img_bgr <= lo) & (diff >= diff_thresh)
    spike_ch = salt_ch | pepp_ch
    frac = float(np.any(spike_ch, axis=2).mean())
    if frac < density_thresh:
        return (img_bgr, False) if return_triggered else img_bgr

    salt_frac = float(np.any(salt_ch, axis=2).mean())
    pepp_frac = float(np.any(pepp_ch, axis=2).mean())
    if not ((salt_frac >= polarity_min and pepp_frac >= polarity_min) or frac >= single_polarity_thresh):
        return (img_bgr, False) if return_triggered else img_bgr

    out = np.where(spike_ch, med3, img_bgr)
    # Second selective 5x5 pass cleans adjacent 2-px clumps under heavy impulse corruption.
    if frac >= single_polarity_thresh:
        med5 = cv2.medianBlur(out, 5)
        diff2 = np.abs(out.astype(np.int16) - med5.astype(np.int16))
        spike2 = ((out <= lo) | (out >= hi)) & (diff2 >= diff_thresh)
        out = np.where(spike2, med5, out)
    return (out, True) if return_triggered else out


def remove_rain_streaks(
    img_bgr,
    *,
    min_lines=5,
    diff_thresh=30,
    max_sat_spread=28,
    min_gray=155,
    return_triggered=False,
):
    """Inpaint thin (1-2px) elongated neutral-white rain streaks at native resolution."""
    h, w = img_bgr.shape[:2]
    if min(h, w) < 24:
        return (img_bgr, False) if return_triggered else img_bgr

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mx = img_bgr.max(axis=2).astype(np.int16)
    mn = img_bgr.min(axis=2).astype(np.int16)
    low_sat = (mx - mn) <= max_sat_spread
    med3 = cv2.medianBlur(gray, 3)
    diff = gray.astype(np.int16) - med3.astype(np.int16)
    cand = (diff >= diff_thresh) & low_sat & (gray >= min_gray)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    line_ids = []
    for i in range(1, n_lbl):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        long_s = max(bw, bh)
        if long_s >= 5 and area >= 4 and (area / float(long_s)) <= 2.3 and bh >= bw:
            line_ids.append(i)

    if len(line_ids) < min_lines:
        return (img_bgr, False) if return_triggered else img_bgr

    mask = np.isin(labels, line_ids).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    out = cv2.inpaint(img_bgr, mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)
    return (out, True) if return_triggered else out


def remove_channel_cast(
    img_bgr,
    *,
    excess_thresh=42.0,
    safe_margin=8.0,
    return_triggered=False,
):
    """Cancel extreme single-channel additive cast using the 2nd-percentile dark floor."""
    f = img_bgr.astype(np.float32)
    p2 = np.percentile(f.reshape(-1, 3), 2, axis=0)
    excess = p2 - float(p2.min())
    if float(excess.max()) <= excess_thresh:
        return (img_bgr, False) if return_triggered else img_bgr

    shift = np.maximum(0.0, excess - float(safe_margin))
    out = np.clip(f - shift[None, None, :], 0.0, 255.0)
    p95 = np.percentile(out.reshape(-1, 3), 95, axis=0)
    for ch in range(3):
        if shift[ch] > 10.0 and p95[ch] > 180.0:
            other_med = float(np.median([p95[j] for j in range(3) if j != ch]))
            if p95[ch] > other_med * 1.18 and other_med > 40.0:
                gain = float(np.clip((other_med * 1.05) / p95[ch], 0.55, 1.0))
                out[:, :, ch] *= gain
    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return (out_u8, True) if return_triggered else out_u8


def restore_acquisition_defects(
    img_bgr,
    *,
    denoise_impulses=True,
    denoise_rain=True,
    fix_channel_cast=True,
    return_triggered=False,
):
    """Run gated native-resolution impulse, rain-streak, and channel-cast restoration."""
    out = img_bgr
    t1 = t3 = t4 = False
    if denoise_impulses:
        out, t1 = remove_impulse_noise(out, return_triggered=True)
    if denoise_rain:
        out, t3 = remove_rain_streaks(out, return_triggered=True)
    if fix_channel_cast:
        out, t4 = remove_channel_cast(out, return_triggered=True)
    if return_triggered:
        return out, (t1, t3, t4)
    return out


__all__ = [
    "remove_impulse_noise",
    "remove_rain_streaks",
    "remove_channel_cast",
    "restore_acquisition_defects",
]
