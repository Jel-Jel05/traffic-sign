"""Canonical sign, inner-pictogram, and left-digit normalization.

This module is intentionally independent of feature extraction and classification.
Every output is fixed-size and deterministic for a given SegResult and config.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from feature_extraction.config import CanonicalConfig


@dataclass(frozen=True)
class CanonicalResult:
    sign: np.ndarray
    sign_mask: np.ndarray
    inner: np.ndarray
    inner_mask: np.ndarray
    inner_binary: np.ndarray
    left_digit: np.ndarray
    affine: np.ndarray | None


def _validate(raw_bgr: np.ndarray, seg_result, cfg: CanonicalConfig) -> None:
    if not isinstance(raw_bgr, np.ndarray) or raw_bgr.dtype != np.uint8:
        raise ValueError("raw_bgr must be a uint8 numpy array")
    if raw_bgr.ndim != 3 or raw_bgr.shape[2] != 3:
        raise ValueError("raw_bgr must be an HxWx3 BGR image")
    if seg_result is None:
        raise ValueError("seg_result is required")
    if seg_result.G is None or seg_result.inner is None:
        raise ValueError("seg_result must contain G and inner")
    if cfg.sign_size <= 0 or cfg.inner_size <= 0 or cfg.left_digit_size <= 0:
        raise ValueError("Canonical output sizes must be positive")


def _ordered_vertices(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return reliable top, bottom-left, bottom-right vertex ordering."""
    points = np.asarray(vertices, dtype=np.float32).reshape(3, 2)

    # A vertex on the wrong side of the horizontal midline is used as the apex;
    # for inverted triangles, the sign is normalized as well as the model permits.
    top_index = int(np.argmin(points[:, 1]))
    top = points[top_index]
    rest = np.delete(points, top_index, axis=0)
    rest = rest[np.argsort(rest[:, 0])]
    left, right = rest

    return top, left, right


def _triangle_destination(cfg: CanonicalConfig) -> np.ndarray:
    s = cfg.sign_size
    m = float(np.clip(cfg.triangle_margin, 0.0, 0.45)) * s
    side_height = s - 2.0 * m
    top_y = m
    bottom_y = m + (np.sqrt(3.0) / 2.0) * side_height
    half = side_height / 2.0
    center_x = s / 2.0
    return np.array([
        [center_x, top_y],
        [center_x - half, bottom_y],
        [center_x + half, bottom_y],
    ], dtype=np.float32)


def canonical_sign(raw_bgr: np.ndarray, seg_result, cfg: CanonicalConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return canonical sign BGR, sign mask, and optional triangle affine transform."""
    _validate(raw_bgr, seg_result, cfg)

    G = np.asarray(seg_result.G)
    if G.shape != raw_bgr.shape[:2]:
        G = cv2.resize(G.astype(np.float32), (raw_bgr.shape[1], raw_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

    G = (G > 0).astype(np.uint8)
    model = getattr(seg_result, "model", {}) or {}
    confidence = float(getattr(seg_result, "confidence", 0.0))

    is_triangle = (
        getattr(seg_result, "shape", "") == "triangle"
        and confidence > cfg.triangle_confidence_min
        and model.get("type") == "triangle"
        and "verts" in model
    )

    if is_triangle:
        src_vertices = np.asarray(model["verts"], dtype=np.float32)
        top, left, right = _ordered_vertices(src_vertices)
        src = np.array([top, left, right], dtype=np.float32)
        dst = _triangle_destination(cfg)

        affine = cv2.getAffineTransform(src, dst)
        sign = cv2.warpAffine(
            raw_bgr,
            affine,
            (cfg.sign_size, cfg.sign_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        sign_mask = cv2.warpAffine(
            G,
            affine,
            (cfg.sign_size, cfg.sign_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        sign_mask = (sign_mask > 0).astype(np.uint8)
        return sign, sign_mask, affine

    ys, xs = np.nonzero(G)
    if len(xs) == 0:
        sign = cv2.resize(raw_bgr, (cfg.sign_size, cfg.sign_size), interpolation=cv2.INTER_AREA)
        return sign, np.ones((cfg.sign_size, cfg.sign_size), dtype=np.uint8), None

    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    pad = max(0, int(cfg.sign_padding))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(G.shape[1] - 1, x1 + pad)
    y1 = min(G.shape[0] - 1, y1 + pad)

    sign = cv2.resize(raw_bgr[y0:y1 + 1, x0:x1 + 1], (cfg.sign_size, cfg.sign_size), interpolation=cv2.INTER_AREA)
    sign_mask = cv2.resize(G[y0:y1 + 1, x0:x1 + 1], (cfg.sign_size, cfg.sign_size), interpolation=cv2.INTER_NEAREST)
    return sign, (sign_mask > 0).astype(np.uint8), None


def canonical_inner(seg_result, cfg: CanonicalConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return the canonical inner gray_norm patch and canonical inner mask."""
    gray_norm = np.asarray(seg_result.gray_norm)
    inner = np.asarray(seg_result.inner)

    if gray_norm.ndim == 3:
        gray_norm = cv2.cvtColor(gray_norm, cv2.COLOR_BGR2GRAY)
    gray_norm = np.nan_to_num(gray_norm).astype(np.float32)

    if gray_norm.max() > 1.0:
        gray_u8 = np.clip(gray_norm, 0, 255).astype(np.uint8)
    else:
        gray_u8 = np.clip(gray_norm * 255.0, 0, 255).astype(np.uint8)

    inner = (inner > 0).astype(np.uint8)
    ys, xs = np.nonzero(inner)

    if len(xs) == 0:
        return cv2.resize(gray_u8, (cfg.inner_size, cfg.inner_size), interpolation=cv2.INTER_AREA), cv2.resize(inner, (cfg.inner_size, cfg.inner_size), interpolation=cv2.INTER_NEAREST)

    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    pad = max(0, int(cfg.inner_padding))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(gray_u8.shape[1] - 1, x1 + pad)
    y1 = min(gray_u8.shape[0] - 1, y1 + pad)

    patch = cv2.resize(gray_u8[y0:y1 + 1, x0:x1 + 1], (cfg.inner_size, cfg.inner_size), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(inner[y0:y1 + 1, x0:x1 + 1], (cfg.inner_size, cfg.inner_size), interpolation=cv2.INTER_NEAREST)
    return patch, (mask > 0).astype(np.uint8)


def _clean_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == index] = 1
    return cleaned


def _cleanup_enabled(cfg: CanonicalConfig) -> bool:
    return cfg.inner_mask_ratio > 0.0 or cfg.drop_border_components


def _circular_interior_mask(size: int, ratio: float) -> np.ndarray:
    yy, xx = np.ogrid[:size, :size]
    center = (size - 1) / 2.0
    radius = float(ratio) * (size / 2.0)
    return (((yy - center) ** 2 + (xx - center) ** 2) <= radius ** 2).astype(np.uint8)


def _drop_border_components(ink: np.ndarray, boundary_mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop connected components touching the outer boundary of ``boundary_mask``."""
    mask_u8 = (boundary_mask > 0).astype(np.uint8)
    eroded = cv2.erode(
        mask_u8,
        np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    boundary = (mask_u8 > 0) & (eroded == 0)
    if not np.any(boundary):
        return ink

    _, labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    touching = np.unique(labels[boundary])
    touching = touching[touching != 0]
    if touching.size == 0:
        return ink

    cleaned = ink.copy()
    cleaned[np.isin(labels, touching)] = 0
    if int(cleaned.sum()) < min_area:
        return ink
    return cleaned


def _binarize_inner(inner_gray: np.ndarray, inner_mask: np.ndarray, cfg: CanonicalConfig) -> np.ndarray:
    gray = np.asarray(inner_gray, dtype=np.uint8)
    include = inner_mask > 0

    if cfg.sauvola_window > 1:
        try:
            from skimage.filters import threshold_sauvola
            window = int(cfg.sauvola_window)
            if window % 2 == 0:
                window += 1
            threshold = threshold_sauvola(gray, window_size=window, k=cfg.sauvola_k)
            ink = (gray < threshold).astype(np.uint8)
        except (ImportError, ValueError, cv2.error):
            ink = np.zeros_like(gray, dtype=np.uint8)
    else:
        ink = np.zeros_like(gray, dtype=np.uint8)

    # Outside the inner patch, ink is never valid.
    ink &= include

    if ink.sum() == 0 and cfg.otsu_fallback:
        pixels = gray[include]
        if pixels.size:
            _, ink_otsu = cv2.threshold(pixels.reshape(-1, 1).astype(np.uint8), 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            ink_otsu = ink_otsu.reshape(pixels.shape)
            ink = np.zeros_like(gray, dtype=np.uint8)
            ink[include] = ink_otsu

    kernel_size = max(1, int(cfg.morph_kernel_size))
    if kernel_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)

    ink = _clean_components(ink, max(1, int(cfg.min_ink_component_area)))

    # Handle polarity: sign-digit ink should be the minority inside the inner area.
    if ink.sum() > include.sum() * 0.5:
        ink = ((include > 0) & (ink == 0)).astype(np.uint8)
        ink = _clean_components(ink, max(1, int(cfg.min_ink_component_area)))

    return ink

def _split_left_digit(ink: np.ndarray, cfg: CanonicalConfig) -> np.ndarray:
    """Crop the left digit, splitting touching digits by the projection valley."""
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return np.zeros((cfg.left_digit_size, cfg.left_digit_size), dtype=np.uint8)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    # If both digits are present as one component, split near the configured center.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count > 2:
        # Component count is useful for a future split heuristic, but projection
        # valleys are already checked below and are more stable for touching digits.
        pass

    column_sums = ink.sum(axis=0)
    split_start = int(np.clip(cfg.digit_split_fraction * ink.shape[1], 0, ink.shape[1] - 1))
    left_limit = max(1, x0)
    search_left = max(left_limit, split_start - int(cfg.split_valley_width))
    search_right = min(ink.shape[1] - 1, split_start + int(cfg.split_valley_width))

    if search_right > search_left:
        valley = search_left + int(np.argmin(column_sums[search_left:search_right + 1]))
    else:
        valley = split_start

    left_digit = ink[:, :valley + 1].copy()
    lys, lxs = np.nonzero(left_digit)
    if len(lxs) == 0:
        left_digit = ink[:, :max(valley + 1, int(0.55 * ink.shape[1]))].copy()
        lys, lxs = np.nonzero(left_digit)

    if len(lxs) == 0:
        return np.zeros((cfg.left_digit_size, cfg.left_digit_size), dtype=np.uint8)

    lx0, lx1 = int(lxs.min()), int(lxs.max())
    ly0, ly1 = int(lys.min()), int(lys.max())

    tight = left_digit[ly0:ly1 + 1, lx0:lx1 + 1]
    h, w = tight.shape
    if h == 0 or w == 0:
        return np.zeros((cfg.left_digit_size, cfg.left_digit_size), dtype=np.uint8)

    if _cleanup_enabled(cfg) and w > 1.15 * h and w >= 4:
        tight_cols = tight.sum(axis=0)
        s_left = max(1, int(0.25 * w))
        s_right = min(w - 1, int(0.75 * w))
        if s_right > s_left:
            split_x = s_left + int(np.argmin(tight_cols[s_left:s_right + 1]))
            candidate = tight[:, :split_x + 1]
            cys, cxs = np.nonzero(candidate)
            if len(cxs) > 0:
                tight = candidate[int(cys.min()):int(cys.max()) + 1, int(cxs.min()):int(cxs.max()) + 1]
                h, w = tight.shape

    pad = max(0.0, float(cfg.digit_padding))
    target = cfg.left_digit_size
    usable = max(1.0, target * (1.0 - 2.0 * pad))
    scale = usable / max(h, w)
    rw = max(1, int(round(w * scale)))
    rh = max(1, int(round(h * scale)))

    resized = cv2.resize(tight, (rw, rh), interpolation=cv2.INTER_NEAREST)
    resized = (resized > 0).astype(np.uint8)

    canvas = np.zeros((target, target), dtype=np.uint8)
    ox = (target - rw) // 2
    oy = (target - rh) // 2
    canvas[oy:oy + rh, ox:ox + rw] = resized
    return canvas


def isolate_left_digit(inner_gray: np.ndarray, inner_mask: np.ndarray, cfg: CanonicalConfig) -> np.ndarray:
    ink = _binarize_inner(inner_gray, inner_mask, cfg)
    return _split_left_digit(ink, cfg)


def normalize_sign(raw_bgr: np.ndarray, seg_result, cfg: CanonicalConfig | None = None) -> CanonicalResult:
    """Build all canonical outputs for one raw image and SegResult."""
    if cfg is None:
        cfg = CanonicalConfig()

    sign, sign_mask, affine = canonical_sign(raw_bgr, seg_result, cfg)

    inner_patch, inner_mask = canonical_inner(seg_result, cfg)

    if affine is not None:
        gray = np.asarray(seg_result.gray_norm)
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.max() > 1.0:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        else:
            gray = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
        inner_gray_warped = cv2.warpAffine(
            gray,
            affine,
            (cfg.sign_size, cfg.sign_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        inner_mask_warped = cv2.warpAffine(
            np.asarray(seg_result.inner).astype(np.uint8),
            affine,
            (cfg.sign_size, cfg.sign_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        ys, xs = np.nonzero(inner_mask_warped)
        if len(xs):
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
            p = max(0, int(cfg.inner_padding))
            x0, y0 = max(0, x0 - p), max(0, y0 - p)
            x1 = min(cfg.sign_size - 1, x1 + p)
            y1 = min(cfg.sign_size - 1, y1 + p)
            inner_patch = cv2.resize(inner_gray_warped[y0:y1 + 1, x0:x1 + 1], (cfg.inner_size, cfg.inner_size), interpolation=cv2.INTER_AREA)
            inner_mask = cv2.resize(inner_mask_warped[y0:y1 + 1, x0:x1 + 1], (cfg.inner_size, cfg.inner_size), interpolation=cv2.INTER_NEAREST)
            inner_mask = (inner_mask > 0).astype(np.uint8)

    orig_inner_mask = inner_mask.copy()
    if cfg.inner_mask_ratio > 0.0:
        circle = _circular_interior_mask(cfg.inner_size, cfg.inner_mask_ratio)
        inner_mask = (inner_mask & circle).astype(np.uint8)

    if _cleanup_enabled(cfg):
        bin_mask = orig_inner_mask if cfg.drop_border_components else inner_mask
        inner_binary = _binarize_inner(inner_patch, bin_mask, cfg)
        min_area = max(1, int(cfg.min_ink_component_area))
        if cfg.drop_border_components:
            inner_binary = _drop_border_components(inner_binary, orig_inner_mask, min_area)
        if cfg.inner_mask_ratio > 0.0:
            inner_binary = (inner_binary & inner_mask).astype(np.uint8)
        inner_binary = cv2.morphologyEx(inner_binary, cv2.MORPH_CLOSE, np.ones((2, 2), dtype=np.uint8))
        inner_binary = _clean_components(inner_binary, min_area)
    else:
        inner_binary = _binarize_inner(inner_patch, inner_mask, cfg)

    left_digit = _split_left_digit(inner_binary, cfg)

    return CanonicalResult(
        sign=sign,
        sign_mask=sign_mask,
        inner=inner_patch,
        inner_mask=inner_mask,
        inner_binary=inner_binary,
        left_digit=left_digit,
        affine=affine,
    )


def normalize_sign_safe(
    raw_bgr: np.ndarray,
    seg_result,
    cfg: CanonicalConfig | None = None,
) -> CanonicalResult:
    """
    Wrap `normalize_sign` in try/except and return deterministic zero arrays
    of configured shapes on bad inputs.
    """
    if cfg is None:
        cfg = CanonicalConfig()

    try:
        return normalize_sign(raw_bgr, seg_result, cfg)
    except Exception:
        sign_shape = (cfg.sign_size, cfg.sign_size, 3)
        inner_shape = (cfg.inner_size, cfg.inner_size)
        digit_shape = (cfg.left_digit_size, cfg.left_digit_size)
        return CanonicalResult(
            sign=np.zeros(sign_shape, dtype=np.uint8),
            sign_mask=np.zeros((cfg.sign_size, cfg.sign_size), dtype=np.uint8),
            inner=np.zeros(inner_shape, dtype=np.uint8),
            inner_mask=np.zeros(inner_shape, dtype=np.uint8),
            inner_binary=np.zeros((cfg.inner_size, cfg.inner_size), dtype=np.uint8),
            left_digit=np.zeros(digit_shape, dtype=np.uint8),
            affine=None,
        )
