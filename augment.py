"""OWNER: Member A (Robustness).
Contract: augment(img_bgr, rng: np.random.Generator) -> img_bgr (same shape/dtype)
Hard multi-defect acquisition augmentation covering:
  - salt & pepper impulse noise (3-10%)
  - square/rectangular white glare patches & smooth radial glare/fog
  - multiple small black cutout boxes & opaque occluders
  - strong rotations (+-12..25 deg), perspective tilt, zoom-out, and shifts
  - heavy Gaussian, directional motion, and box blurs
  - strong Gaussian sensor noise, blocky pixelation, and harsh JPEG compression
  - 1-defect (40%), 2-defect (42%), and 3-defect (18%) cross-category mixtures
Used by train.py only (never at prediction time).

Preview: python augment.py data/0/00000_00000_00000.png   -> writes augment_preview.png
"""
import sys

import cv2
import numpy as np


# Cross-category defect probabilities (sampled without repeating categories in mixtures).
DEFECT_PROBS = {
    "hard_rotate": 0.11,
    "loose_bg": 0.09,
    "hard_blur": 0.14,
    "pixelate_jpeg": 0.09,
    "black_boxes": 0.15,
    "sq_white_glare": 0.11,
    "smooth_glare": 0.08,
    "thick_rain_snow": 0.09,
    "gauss_noise": 0.08,
    "salt_pepper": 0.06,
}

# Mixture depth: 35% single strong defect, 43% pair, 22% triple across distinct categories.
MIXTURE_COUNTS = (1, 2, 3)
MIXTURE_PROBS = (0.35, 0.43, 0.22)

# Categories prevent redundant stacking (e.g. two blurs or two noises on the same copy).
DEFECT_CATEGORY = {
    "hard_rotate": "geom",
    "loose_bg": "geom",
    "hard_blur": "blur",
    "pixelate_jpeg": "blur",
    "black_boxes": "occl",
    "sq_white_glare": "glare",
    "smooth_glare": "glare",
    "thick_rain_snow": "weather",
    "salt_pepper": "noise",
    "gauss_noise": "noise",
}

SMALL = 34
DARK = 65
BRIGHT = 175
MAX_DIGIT_COVER = 0.34


def _light_geometry(img, rng):
    """Light alignment jitter when hard_rotate is not in the mixture."""
    h, w = img.shape[:2]
    ang = float(rng.uniform(-6.0, 6.0))
    scale = float(rng.uniform(0.92, 1.08))
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, scale)
    m[0, 2] += float(rng.uniform(-0.05, 0.05)) * w
    m[1, 2] += float(rng.uniform(-0.05, 0.05)) * h
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def _photometric(img, rng, mean_luma):
    """Contrast, brightness, gamma, uneven illumination, and mild white-balance jitter."""
    f = img.astype(np.float32) / 255.0
    if mean_luma < DARK:
        # Don't crush already-dark signs into pure black.
        alpha = float(rng.uniform(0.88, 1.38))
        beta = float(rng.uniform(-0.03, 0.14))
        gamma = float(rng.uniform(0.62, 1.0))
    elif mean_luma > BRIGHT:
        # Don't bleach already sun-flared signs into pure white.
        alpha = float(rng.uniform(0.65, 1.05))
        beta = float(rng.uniform(-0.12, 0.03))
        gamma = float(rng.uniform(0.95, 1.45))
    else:
        alpha = float(rng.uniform(0.45 if mean_luma >= 90 else 0.65, 1.32))
        beta = float(rng.uniform(-0.10, 0.10))
        gamma = float(rng.uniform(0.70, 1.45))
    f = np.clip(f * alpha + beta, 0.0, 1.0) ** gamma
    gains = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
    f = np.clip(f * gains, 0.0, 1.0)
    if rng.random() < 0.25:
        h, w = img.shape[:2]
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = ((xx / max(w, 1) - 0.5) * np.cos(ang) + (yy / max(h, 1) - 0.5) * np.sin(ang)) + 0.5
        lo = float(rng.uniform(0.55 if mean_luma < DARK else 0.35, 0.70))
        hi = float(rng.uniform(1.02, 1.12 if mean_luma > BRIGHT else 1.30))
        f = np.clip(f * (lo + (hi - lo) * np.clip(g, 0.0, 1.0))[..., None], 0.0, 1.0)
    return (f * 255.0).round().astype(np.uint8)


def _hard_rotate(img, rng, scale_strength=1.0, **_):
    """Strong rotation (+-10..32 deg), zoom-out/in, shift, and perspective tilt."""
    h, w = img.shape[:2]
    sign = -1.0 if rng.random() < 0.5 else 1.0
    ang = sign * float(rng.uniform(10.0, 32.0)) * scale_strength
    zoom = float(rng.uniform(0.68, 1.14))
    shift = 0.12 * scale_strength
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, zoom)
    m[0, 2] += float(rng.uniform(-shift, shift)) * w
    m[1, 2] += float(rng.uniform(-shift, shift)) * h
    if rng.random() < 0.50:
        out = cv2.warpAffine(
            img, m, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
    else:
        out = cv2.warpAffine(
            img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    # Perspective tilt (off-angle camera).
    if rng.random() < 0.50:
        j = 0.13 * scale_strength
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = src + np.column_stack([
            rng.uniform(-j, j, 4) * w,
            rng.uniform(-j, j, 4) * h,
        ]).astype(np.float32)
        pm = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(out, pm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def _loose_bg(img, rng, scale_strength=1.0, **_):
    """Simulate loose detector crops (18-38% blurred background border around the sign)."""
    h, w = img.shape[:2]
    pad_frac = float(rng.uniform(0.18, 0.38)) * scale_strength
    ph = max(2, int(round(h * pad_frac)))
    pw = max(2, int(round(w * pad_frac)))
    H, W = h + 2 * ph, w + 2 * pw
    # Textured natural-like sky/road/foliage background (avoid pure flat constant).
    base_col = rng.integers(25, 200, size=(1, 1, 3), dtype=np.int16)
    noise = rng.integers(-45, 46, size=(H, W, 3), dtype=np.int16)
    bg = np.clip(base_col + noise, 0, 255).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (9, 9), 0)
    # Slight off-center placement inside the padded frame.
    dy = int(rng.integers(-max(1, ph // 2), max(2, ph // 2 + 1)))
    dx = int(rng.integers(-max(1, pw // 2), max(2, pw // 2 + 1)))
    y0 = max(0, min(H - h, ph + dy))
    x0 = max(0, min(W - w, pw + dx))
    bg[y0:y0 + h, x0:x0 + w] = img
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA)


def _hard_blur(img, rng, scale_strength=1.0, **_):
    """Heavy Gaussian, directional motion, or box/defocus blur scaled to resolution."""
    side = min(img.shape[:2])
    mode = int(rng.integers(0, 3))
    if mode == 0:
        hi = (1.35 if side < 40 else (2.00 if side < 55 else 2.60)) * scale_strength
        lo = min(0.85, hi * 0.55)
        sigma = float(rng.uniform(lo, max(lo + 0.1, hi)))
        return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if mode == 1:
        choices = [3] if side < 38 else ([3, 5] if side < 52 else [5, 7, 9])
        k = int(rng.choice(choices))
        if scale_strength < 0.9 and k > 5:
            k = 5
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        ang = float(rng.uniform(0.0, 180.0))
        m = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), ang, 1.0)
        kernel = cv2.warpAffine(kernel, m, (k, k))
        s = float(kernel.sum())
        if s > 1e-6:
            kernel /= s
        return cv2.filter2D(img, -1, kernel)
    k = 3 if (side < 50 or scale_strength < 0.9) else int(rng.choice([3, 5]))
    return cv2.blur(img, (k, k))


def _salt_pepper(img, rng, scale_strength=1.0, **_):
    """Strong salt-and-pepper impulse noise (3-9% pixels flipped to 0 or 255)."""
    h, w = img.shape[:2]
    out = img.copy()
    amount = float(rng.uniform(0.03, 0.09)) * scale_strength
    if rng.random() < 0.75:
        # Monochrome impulses (classic black/white salt & pepper).
        r = rng.random((h, w))
        out[r < amount * 0.5] = 0
        out[r > 1.0 - amount * 0.5] = 255
    else:
        # Per-channel impulses (chromatic sensor dead/hot pixels).
        r = rng.random((h, w, 3))
        out[r < amount * 0.5] = 0
        out[r > 1.0 - amount * 0.5] = 255
    return out


def _gauss_noise(img, rng, scale_strength=1.0, **_):
    """Strong realistic sensor noise (luminance-correlated + chroma, damped on tiny/dark signs)."""
    side = min(img.shape[:2])
    damp = 1.0
    if float(img.mean()) < DARK:
        damp *= 0.70
    if side < 42:
        damp *= 0.78
    sigma = float(rng.uniform(14.0, 38.0)) * scale_strength * damp
    # Mix correlated luminance grain (70%) + independent RGB chroma noise (30%) so digits remain readable.
    h, w = img.shape[:2]
    luma_n = rng.normal(0.0, sigma * 0.84, (h, w, 1)).astype(np.float32)
    chroma_n = rng.normal(0.0, sigma * 0.55, (h, w, 3)).astype(np.float32)
    return np.clip(img.astype(np.float32) + luma_n + chroma_n, 0.0, 255.0).astype(np.uint8)


def _sq_white_glare(img, rng, scale_strength=1.0, centre_used=None, **_):
    """1-3 bright square/rectangular white glare patches (crisp or softly feathered)."""
    h, w = img.shape[:2]
    centre = np.zeros((h, w), np.uint8)
    cv2.circle(centre, (w // 2, h // 2), max(1, int(0.24 * min(h, w))), 1, -1)
    centre_area = max(int(centre.sum()), 1)

    out = img.astype(np.float32)
    n_boxes = int(rng.integers(1, 4))
    acc_centre = np.zeros((h, w), np.uint8) if centre_used is None else centre_used
    bright_damp = 0.75 if float(img.mean()) > BRIGHT else 1.0
    for _ in range(n_boxes):
        placed = None
        for _try in range(6):
            cand = np.zeros((h, w), np.uint8)
            # Square or rectangular glare box.
            bh = max(3, int(round(rng.uniform(0.16, 0.44) * h * scale_strength)))
            bw = bh if rng.random() < 0.60 else max(3, int(round(rng.uniform(0.16, 0.46) * w * scale_strength)))
            bw = min(bw, w)
            bh = min(bh, h)
            y0 = int(rng.integers(0, max(1, h - bh + 1)))
            x0 = int(rng.integers(0, max(1, w - bw + 1)))
            if rng.random() < 0.35:
                # Slightly rotated white glare square.
                cx, cy = x0 + bw / 2.0, y0 + bh / 2.0
                rect = ((cx, cy), (float(bw), float(bh)), float(rng.uniform(-35.0, 35.0)))
                pts = np.round(cv2.boxPoints(rect)).astype(np.int32)
                cv2.fillConvexPoly(cand, pts, 1, lineType=cv2.LINE_8)
            else:
                cand[y0:y0 + bh, x0:x0 + bw] = 1
            if int(((acc_centre | cand) & centre).sum()) <= MAX_DIGIT_COVER * centre_area:
                placed = cand
                acc_centre |= cand
                break
        if placed is None:
            continue
        mask_f = placed.astype(np.float32)
        if rng.random() < 0.45:
            mask_f = cv2.GaussianBlur(mask_f, (3, 3), 0)
        alpha = float(rng.uniform(0.55, 0.95)) * bright_damp * mask_f
        white_val = float(rng.uniform(238.0, 255.0))
        out = out * (1.0 - alpha[..., None]) + white_val * alpha[..., None]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _black_boxes(img, rng, scale_strength=1.0, centre_used=None, **_):
    """Multiple small black cutout boxes (CoarseDropout) or opaque occluder blocks/polygons."""
    h, w = img.shape[:2]
    centre = np.zeros((h, w), np.uint8)
    cv2.circle(centre, (w // 2, h // 2), max(1, int(0.24 * min(h, w))), 1, -1)
    centre_area = max(int(centre.sum()), 1)

    acc_centre = np.zeros((h, w), np.uint8) if centre_used is None else centre_used
    mask = np.zeros((h, w), np.uint8)
    if rng.random() < 0.65:
        # 2-6 scattered small black boxes (Cutout / CoarseDropout).
        n_boxes = int(rng.integers(2, 7))
        for _ in range(n_boxes):
            for _try in range(6):
                cand = np.zeros((h, w), np.uint8)
                bh = max(2, int(round(rng.uniform(0.10, 0.24) * h * scale_strength)))
                bw = max(2, int(round(rng.uniform(0.10, 0.24) * w * scale_strength)))
                y0 = int(rng.integers(0, max(1, h - bh + 1)))
                x0 = int(rng.integers(0, max(1, w - bw + 1)))
                cand[y0:y0 + bh, x0:x0 + bw] = 1
                if int(((acc_centre | mask | cand) & centre).sum()) <= MAX_DIGIT_COVER * centre_area:
                    mask |= cand
                    break
    else:
        # Single larger opaque block or dark polygon occluder.
        for _try in range(6):
            cand = np.zeros((h, w), np.uint8)
            if rng.random() < 0.50:
                bh = max(3, int(round(rng.uniform(0.24, 0.50) * h * scale_strength)))
                bw = max(3, int(round(rng.uniform(0.24, 0.50) * w * scale_strength)))
                y0 = int(rng.integers(0, max(1, h - bh + 1)))
                x0 = int(rng.integers(0, max(1, w - bw + 1)))
                cand[y0:y0 + bh, x0:x0 + bw] = 1
            else:
                n = int(rng.integers(4, 9))
                cx = float(rng.uniform(0.15, 0.85) * w)
                cy = float(rng.uniform(0.15, 0.85) * h)
                spread = float(rng.uniform(0.30, 0.62) * min(h, w) * scale_strength)
                pts = np.stack(
                    [cx + rng.uniform(-1.0, 1.0, n) * spread,
                     cy + rng.uniform(-1.0, 1.0, n) * spread],
                    axis=1,
                )
                cv2.fillPoly(cand, [np.round(pts).astype(np.int32)], 1, lineType=cv2.LINE_8)
            if int(((acc_centre | cand) & centre).sum()) <= MAX_DIGIT_COVER * centre_area:
                mask = cand
                break

    if not np.any(mask):
        return img
    acc_centre |= mask
    # 70% dark/black occluder, 30% colored/foliage/pole opaque occluder.
    if rng.random() < 0.70:
        c = int(rng.integers(0, 42))
        col = (c, c, c)
    elif rng.random() < 0.50:
        # Greenish foliage occluder (BGR).
        col = (int(rng.integers(15, 65)), int(rng.integers(75, 165)), int(rng.integers(20, 80)))
    else:
        col = tuple(int(v) for v in rng.integers(30, 235, 3))
    alpha = float(rng.uniform(0.88, 1.0))
    layer = img.copy()
    layer[mask > 0] = col
    return cv2.addWeighted(layer, alpha, img, 1.0 - alpha, 0.0)


def _thick_rain_snow(img, rng, scale_strength=1.0, **_):
    """Thick 2-3px diagonal white rain streaks or dense snow + atmospheric fog haze."""
    h, w = img.shape[:2]
    side = min(h, w)
    if rng.random() < 0.65:
        out = img.copy()
        n_lines = max(5, int(round(rng.integers(8, 17) * scale_strength)))
        thick = 1 if side < 36 else (2 if side < 72 else int(rng.choice([2, 3])))
        slant = int(rng.integers(-7, 8))
        val = int(rng.integers(205, 250))
        for _ in range(n_lines):
            x0 = int(rng.integers(0, w))
            y0 = int(rng.integers(0, h))
            dy = int(rng.integers(max(4, h // 7), max(6, h // 3)))
            dx = slant + int(rng.integers(-2, 3))
            cv2.line(out, (x0, y0), (x0 + dx, y0 + dy), (val, val, val), thickness=thick, lineType=cv2.LINE_AA)
        return out
    # Snow + light fog haze
    a = float(rng.uniform(0.18, 0.36)) * scale_strength
    if float(img.mean()) > BRIGHT:
        a *= 0.55
    f = img.astype(np.float32) * (1.0 - a) + 235.0 * a
    n_flakes = max(10, min(60, (h * w) // 160))
    for _ in range(n_flakes):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = max(1, int(rng.integers(1, max(2, side // 22))))
        cv2.circle(f, (cx, cy), r, (245, 245, 245), -1)
    return np.clip(f, 0, 255).astype(np.uint8)


def _smooth_glare(img, rng, scale_strength=1.0, **_):
    """Strong radial Gaussian glare hotspots or heavy atmospheric fog/washout."""
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    bright_damp = 0.60 if float(img.mean()) > BRIGHT else 1.0
    if rng.random() < 0.68:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for _ in range(int(rng.integers(1, 4))):
            cx = float(rng.uniform(0.08, 0.92) * w)
            cy = float(rng.uniform(0.08, 0.92) * h)
            sig = float(rng.uniform(0.22, 0.48) * min(h, w))
            peak = float(rng.uniform(0.48, 0.85)) * scale_strength * bright_damp
            a = peak * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
            f = f * (1.0 - a[..., None]) + 255.0 * a[..., None]
    else:
        a = float(rng.uniform(0.32, 0.56)) * scale_strength * bright_damp
        veil = float(rng.uniform(195.0, 240.0))
        f = f * (1.0 - a) + veil * a
    return np.clip(f, 0.0, 255.0).astype(np.uint8)


def _pixelate_jpeg(img, rng, scale_strength=1.0, **_):
    """Strong pixelation, harsh JPEG compression (q=8..30), or both."""
    h, w = img.shape[:2]
    out = img
    do_pix = min(h, w) >= SMALL and rng.random() < 0.65
    do_jpg = (not do_pix) or rng.random() < 0.45
    if do_pix:
        factor = float(rng.uniform(1.8, 3.0)) * scale_strength
        sw = max(10, int(round(w / max(factor, 1.2))))
        sh = max(10, int(round(h / max(factor, 1.2))))
        if sw < w or sh < h:
            small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if do_jpg:
        q = int(rng.integers(8, 32))
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


DEFECTS = {
    "salt_pepper": _salt_pepper,
    "sq_white_glare": _sq_white_glare,
    "black_boxes": _black_boxes,
    "hard_rotate": _hard_rotate,
    "loose_bg": _loose_bg,
    "hard_blur": _hard_blur,
    "gauss_noise": _gauss_noise,
    "smooth_glare": _smooth_glare,
    "thick_rain_snow": _thick_rain_snow,
    "pixelate_jpeg": _pixelate_jpeg,
}

# Physical order: geometry -> blur -> occlusions/glare/weather -> sensor noise -> compression.
APPLY_ORDER = (
    "hard_rotate",
    "loose_bg",
    "hard_blur",
    "black_boxes",
    "sq_white_glare",
    "smooth_glare",
    "thick_rain_snow",
    "gauss_noise",
    "salt_pepper",
    "pixelate_jpeg",
)


def augment_with_info(img_bgr, rng):
    """Apply a 1-, 2-, or 3-defect mixture across distinct categories and return applied names."""
    n_defects = int(rng.choice(MIXTURE_COUNTS, p=MIXTURE_PROBS))
    names = list(DEFECT_PROBS)
    probs = np.array([DEFECT_PROBS[n] for n in names], dtype=float)

    chosen = []
    used_cats = set()
    for _ in range(n_defects):
        p = probs.copy()
        for i, n in enumerate(names):
            if DEFECT_CATEGORY[n] in used_cats:
                p[i] = 0.0
        if p.sum() <= 0.0:
            break
        p /= p.sum()
        pick = names[int(rng.choice(len(names), p=p))]
        chosen.append(pick)
        used_cats.add(DEFECT_CATEGORY[pick])

    # Apply in realistic imaging order (geometry first, noise/compression last).
    ordered = [d for d in APPLY_ORDER if d in chosen]
    has_geom = ("hard_rotate" in ordered) or ("loose_bg" in ordered)
    out = img_bgr if has_geom else _light_geometry(img_bgr, rng)
    out = _photometric(out, rng, mean_luma=float(img_bgr.mean()))

    # Gently temper individual severity when stacking 3 defects, and share center-digit budget
    # between black boxes and white glare squares so digits stay human-readable.
    strength = 1.0 if len(ordered) == 1 else (0.90 if len(ordered) == 2 else 0.80)
    centre_used = np.zeros(out.shape[:2], np.uint8)
    for d in ordered:
        out = DEFECTS[d](out, rng, scale_strength=strength, centre_used=centre_used)
    return out, ordered


def augment(img_bgr, rng):
    """One random hard-augmented variant of a raw BGR image, same shape and dtype."""
    return augment_with_info(img_bgr, rng)[0]


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1], cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {sys.argv[1]}")
    rng = np.random.default_rng(0)
    T = 128

    def tile(im, text):
        t = cv2.resize(im, (T, T), interpolation=cv2.INTER_NEAREST)
        band = np.full((16, T, 3), 255, np.uint8)
        cv2.putText(band, text[:24], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 0, 0), 1,
                    cv2.LINE_AA)
        return np.vstack([band, t])

    tiles = [tile(img, "original")]
    for _ in range(11):
        out, applied = augment_with_info(img, rng)
        tiles.append(tile(out, "+".join(applied)))
    grid = np.vstack([np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(3)])
    cv2.imwrite("augment_preview.png", grid)
    print("wrote augment_preview.png (top-left is the original; captions = defects added)")
