"""Photometric lighting standardization, gamma/CLAHE, and exposure helpers."""

from functools import lru_cache

import cv2
import numpy as np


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
